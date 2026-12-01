"""第12章：CPU 小模型上的真实采样、PPO 与 GRPO 更新。

输入为现有 dense 模型包和 corpus/train.jsonl；使用原 prompt/answer 模板。
每题固定采样一组多 token 回答，包含首个 EOS；达到 cap 也定义为终止，
不对未完成回答作 continuation bootstrap。奖励只在终止时给出：完整 token
序列（含 EOS）与标准答案完全相同为1，否则0。没有伪造/筛选成功样本。

PPO 独立训练 MiniLM critic 和标量 value head。位置 t 的 hidden state
只看 prompt 和已生成前缀，估计下一动作前的 V(s_t)。gamma=1、lambda=1、
终止 bootstrap=0 时，Monte Carlo return 为同条回答的终端 reward，
advantage=return-old_value；不实现其他 gamma/lambda 的 GAE。
GRPO 没有 critic；每题组内奖励减均值、除总体标准差，零方差组优势为0。

两者均冻结实际 rollout 的 old logp，多轮更新复用同一批回答，采用逐 token
ratio/clip，再先按回答长度平均。另加当前策略到固定初始 reference 的全词表
条件 KL，在采样前缀上精确求和；这是教学用的显式 KL 正则，PPO 不把 KL
混入逐 token reward。仅 actor+critic 全批 CPU 更新，无分布式、价值裁剪、
entropy bonus 或续训恢复；报告的训练题奖励不等于泛化提升。

来源：https://arxiv.org/abs/1707.06347
      https://arxiv.org/abs/2402.03300 （GRPO outcome supervision）
"""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

from artifacts import DEFAULT_MODEL_PATH, load_model_package, save_model_package
from data import encode, load_completion_samples
from rl_rollout import group_advantages, rollout_batch, sample_rollouts, sequence_mean
from scoring import completion_log_probs


class Critic(nn.Module):
    """独立复制现有 Decoder，用 final_norm 输出接 value head，不修改 MiniLM。"""

    def __init__(self, actor):
        super().__init__()
        self.decoder = deepcopy(actor)
        self.value_head = nn.Linear(actor.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        captured = []
        handle = self.decoder.final_norm.register_forward_hook(
            lambda module, arguments, output: captured.append(output)
        )
        try:
            self.decoder(input_ids, attention_mask=attention_mask)
        finally:
            handle.remove()
        # 与 shifted labels 对齐：当前位置的表示估计采样下一 token 前的价值。
        return self.value_head(captured[0][:, :-1]).squeeze(-1)


def parameter_delta(model, before):
    return max(
        (parameter.detach() - before[name]).abs().max().item()
        for name, parameter in model.named_parameters()
    )


def train(args):
    torch.manual_seed(args.seed)
    with args.model_path.open("rb") as source:
        source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    actor, package = load_model_package(args.model_path)
    actor.eval()
    vocabulary = package["vocabulary"]
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    samples = load_completion_samples(args.train_file)
    # 在创建目录、更新参数之前检查所有输入都能沿现有 tokenizer 编码。
    for prompt, answer in samples:
        encode(prompt, token_to_id)
        encode(answer, token_to_id)
    args.run_dir.mkdir(parents=True, exist_ok=False)

    reference = deepcopy(actor).requires_grad_(False).eval()
    reference_before = {name: tensor.clone() for name, tensor in reference.state_dict().items()}
    actor_before = {name: parameter.detach().clone() for name, parameter in actor.named_parameters()}
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate, weight_decay=0.0)
    critic = Critic(actor) if args.algorithm == "ppo" else None
    critic_optimizer = None
    critic_before = None
    if critic is not None:
        critic.eval()
        critic_before = {name: parameter.detach().clone() for name, parameter in critic.named_parameters()}
        critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=args.learning_rate, weight_decay=0.0)

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    iterations = []
    for iteration in range(args.iterations):
        rollouts = sample_rollouts(
            actor, samples, token_to_id, args.group_size, args.max_new_tokens, generator
        )
        input_ids, attention_mask, labels, old_logp, rewards = rollout_batch(rollouts, token_to_id["<pad>"])
        with torch.no_grad():
            rescored_logp, mask = completion_log_probs(actor, input_ids, attention_mask, labels)
            replay_error = (rescored_logp - old_logp).abs()[mask].max().item()
            if replay_error > 1e-5:
                raise RuntimeError(f"采样与重评分分布不一致：{replay_error}")
            reference_logp = reference(input_ids, attention_mask=attention_mask)[:, :-1].log_softmax(dim=-1)
            if critic is not None:
                old_values = critic(input_ids, attention_mask).detach()
                returns = rewards[:, None].expand_as(old_values)
                advantages = (returns - old_values) * mask
            else:
                advantages = group_advantages(rewards, args.group_size)[:, None].expand_as(old_logp) * mask

        updates = []
        for epoch in range(args.epochs):
            actor_optimizer.zero_grad(set_to_none=True)
            logp, current_mask = completion_log_probs(actor, input_ids, attention_mask, labels)
            if not torch.equal(mask, current_mask):
                raise RuntimeError("更新过程的回答 mask 改变了")
            ratio = (logp - old_logp).exp()
            clipped_ratio = ratio.clamp(1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
            surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)
            policy_loss = -sequence_mean(surrogate, mask)

            # 词表很小，多做一次前向即可精确求条件 KL，避免把采样估计叫作精确 KL。
            current_logp = actor(input_ids, attention_mask=attention_mask)[:, :-1].log_softmax(dim=-1)
            token_kl = (current_logp.exp() * (current_logp - reference_logp)).sum(dim=-1)
            kl_loss = sequence_mean(token_kl, mask)
            actor_loss = policy_loss + args.kl_beta * kl_loss
            if not torch.isfinite(actor_loss):
                raise RuntimeError("actor loss 不是有限值")
            actor_loss.backward()
            actor_gradient = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0).item()
            actor_optimizer.step()

            value_loss = None
            critic_gradient = None
            if critic is not None:
                critic_optimizer.zero_grad(set_to_none=True)
                values = critic(input_ids, attention_mask)
                value_loss_tensor = 0.5 * sequence_mean((values - returns).square(), mask)
                if not torch.isfinite(value_loss_tensor):
                    raise RuntimeError("critic loss 不是有限值")
                value_loss_tensor.backward()
                critic_gradient = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0).item()
                critic_optimizer.step()
                value_loss = value_loss_tensor.item()

            clipped = ((ratio - 1.0).abs() > args.clip_epsilon).float()
            update = {
                "epoch": epoch + 1,
                "policy_loss": policy_loss.item(),
                "kl": kl_loss.item(),
                "actor_gradient_norm": actor_gradient,
                "value_loss": value_loss,
                "critic_gradient_norm": critic_gradient,
                "ratio_min": ratio[mask].min().item(),
                "ratio_max": ratio[mask].max().item(),
                "clip_fraction": sequence_mean(clipped, mask).item(),
            }
            updates.append(update)
        group_rewards = rewards.reshape(-1, args.group_size)
        item = {
            "iteration": iteration + 1,
            "reward_mean": rewards.mean().item(),
            "group_rewards": group_rewards.tolist(),
            "zero_variance_groups": (group_rewards.std(dim=1, correction=0) == 0).sum().item(),
            "old_logp_replay_max_error": replay_error,
            "rollouts": rollouts,
            "updates": updates,
        }
        iterations.append(item)
        print(f"第 {iteration + 1} 轮 | 奖励 {int(rewards.sum().item())}/{len(rollouts)} | "
              f"actor梯度 {updates[-1]['actor_gradient_norm']:.6f} | "
              f"clip比例 {updates[-1]['clip_fraction']:.3f}")

    reference_unchanged = all(
        torch.equal(reference.state_dict()[name], tensor) for name, tensor in reference_before.items()
    )
    if not reference_unchanged or any(parameter.grad is not None for parameter in reference.parameters()):
        raise RuntimeError("reference 参与了更新")
    model_path = args.run_dir / "model.pt"
    save_model_package(model_path, actor, package)
    reloaded, _ = load_model_package(model_path)
    with torch.no_grad():
        reload_equal = torch.equal(actor(input_ids, attention_mask), reloaded(input_ids, attention_mask))
    if not reload_equal:
        raise RuntimeError("dense 模型保存重载后的输出不一致")
    if critic is not None:
        torch.save({"model_config": package["model_config"], "critic_state_dict": critic.state_dict()}, args.run_dir / "critic.pt")
    report = {
        "algorithm": args.algorithm,
        "source_model": str(args.model_path.resolve()),
        "source_sha256": source_sha256,
        "train_file": str(args.train_file.resolve()),
        "config": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "reward": "完整 sampled token 序列含EOS与本题参考答案exact match为1，否则0",
        "ppo_returns": "终端reward，gamma=lambda=1，EOS与cap均终止、bootstrap=0；无其他GAE设置",
        "grpo_advantages": "每题组内(reward-mean)/population_std，零方差组为0",
        "kl": "采样前缀上的全词表KL(current||initial_reference)，按回答先平均",
        "actor_max_parameter_change": parameter_delta(actor, actor_before),
        "critic_max_parameter_change": parameter_delta(critic, critic_before) if critic is not None else None,
        "reference_unchanged": reference_unchanged,
        "dense_reload_equal": reload_equal,
        "iterations": iterations,
        "limitations": ["CPU微型策略、固定训练题，不证明泛化", "cap定义为episode终止，未实现继续生成的bootstrap", "无价值裁剪、entropy bonus、分布式、训练恢复", "critic.pt仅保存价值模型，不能用普通dense加载器读取"],
    }
    (args.run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"actor最大参数变化：{report['actor_max_parameter_change']:.8f}")
    print(f"兼容原推理入口的模型：{model_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", choices=("ppo", "grpo"), required=True)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--train-file", type=Path, default=Path(__file__).resolve().parent / "corpus" / "train.jsonl")
    parser.add_argument("--run-dir", type=Path, required=True, help="必须是尚不存在的新目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    args = parser.parse_args()
    if args.group_size < 2 or args.max_new_tokens < 2 or args.iterations < 1 or args.epochs < 1:
        parser.error("group-size与max-new-tokens至少为2，iterations与epochs必须为正")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate必须是有限正数")
    if not math.isfinite(args.kl_beta) or args.kl_beta < 0 or not 0 < args.clip_epsilon < 1:
        parser.error("kl-beta必须是有限非负数，clip-epsilon必须在0与1之间")
    train(args)


if __name__ == "__main__":
    main()
