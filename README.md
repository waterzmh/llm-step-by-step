# llm-step-by-step

边教边学

## 学习路线

面向已有后端基础的学习者，沿同一条代码主线逐步增加能力。以下是后续路线规划，各阶段以实际代码、运行结果和学习者操作验收。

**数据与训练基础 → 推理、评估、恢复 → 预算与工程判断 → 后端业务应用 → 按需微调。**

| 阶段与章节 | 学到什么程度就够 | 能解决什么实际问题 | 最小验收 |
| --- | --- | --- | --- |
| 一：01–02，输入与训练契约 | 看懂张量的批次、序列、特征轴；分清输入、标签和 mask；知道 `backward`、`step`、`zero_grad` 各改什么 | 标签错位、截断后没有有效答案、问题部分被错误计分等数据问题 | 对一条真实问答，指出哪些位置参与计算、哪些位置参与 loss，并能修改标签代码 |
| 二：03–05，模型如何学习 | 能追踪“Embedding → Attention → Decoder → logits → loss → 参数更新”；RoPE、GQA 先到能解释作用即可 | 判断最小训练链路是否正常，区分数据问题、梯度问题，以及记忆与泛化 | 完成小数据过拟合，再用未见样本检查，解释训练样本与未见样本表现的差异 |
| 三：06–08，训练到使用的闭环 | 分清预训练、SFT、生成；能固定条件评估；理解 KV cache；能加载权重，并区分加载模型与恢复训练 | 排查“loss 降了却答不对”“同一模型输出不同”“重启后继续训练结果变了” | 固定题集和解码参数做对照；亲手完成一次保存、重载及短程恢复检查 |
| 四：09＋13 的工程部分 | 会检查数据划分、监督 token、真实配置吞吐和训练预算；读懂梯度累积、检查点及完整工程映射 | 判断实验是否值得跑，排查步数、累积、配置和产物兼容问题 | 给出一份实验计划，说明起点、数据、预算、评估及产物；按任务需要选择训练规模 |
| 五：10，任务需要时做 LoRA | 知道哪些参数冻结、哪些更新；能训练、保存并在同一基座上加载 adapter；能比较业务效果 | 调整输出格式、领域表达习惯或特定任务行为 | 对一个明确任务比较基座与适配结果，同时检查其他能力有无退化 |

第一、二阶段共同构成“数据与训练基础”。完成训练与工程闭环后，安排一个后端业务应用练习：接入模型能力，完成结构化输出与程序校验，并验证超时、错误处理和实际效果；例如从接口契约生成测试用例。该应用练习需要在上述训练章节之外补充实现。

11 的 DPO、12 的 PPO/GRPO，以及 13 的 MoE 部分作为按需深入方向。先围绕真实任务建立评估，再决定是否微调或采用更复杂的训练方法。

## 运行

项目环境使用标准目录名 `.venv`。

```bash
.venv/bin/python serve.py
```

依赖记录在 `requirements.txt`，安装到本项目环境：

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

本机已创建 Python 3.13.11 ARM64 环境。重新创建时，应显式选择 ARM64 Python；本机 Intel 版 uv 按版本号自动选择的 x86_64 Python 无法安装这里的 PyTorch 版本。

VS Code 使用 `Python: Select Interpreter`，选择本项目的 `.venv/bin/python`。

## 01｜搭出第一次更新

对应分支：`01_build_first_update`。

本章逐步手敲输入、Embedding、注意力、预测分数、损失、反向传播与一次参数更新。入口为 `main.py`，各步骤随手敲进度逐步补齐。

讲解在聊天中进行，暂不生成 HTML 课件。老师运行通过仅说明代码可执行，掌握情况依据学习者的回答与实际操作记录。

## 02｜Tokenizer、训练数据与标签

对应分支：`02_tokenizer_data_labels`；继承第01章本地提交 `9d29d57`。

- **继承了什么**：`MiniLM`、8项词表、10轮SGD训练和单token预测。
- **本章新增什么**：先手敲教学用空格分词与token编号编码，后续再增加padding、mask与labels。
- **最短阅读顺序**：按本步创建`data.py`的`encode` → 在`main.py`准备文本输入 → 继续使用原模型；`model.py`按需复习。

本步使用显式空格文本`我 爱 学习 。`，生成`[0, 1, 2, 3, 4, 7]`。空格标明token边界；这个教学编码器不负责无空格中文的自动分词，遇到词表外token时明确报错。

第02章仍属于学习路线第一部分；第03章开始时提醒进入第二部分。

## 03｜Attention、RoPE 与 GQA

对应分支：`03_attention_rope_gqa`，继承第 02 章提交 `6c67b39`。本章是第二部分的起点。

- **继承了什么**：文本编码、续写标签、因果与 PAD 遮罩、10 轮 SGD 训练。
- **本章新增什么**：先把单头注意力改为双头，再学习 RoPE 与 GQA。
- **最短阅读顺序**：`main.py` 中的头数配置 → `model.py` 中的拆头、分头计算、合头 → 运行 `main.py`。

## 04｜Decoder、损失与反向传播

当前分支：`04_decoder_loss_backward`，继承第 03 章提交 `b30d207`。

- **继承了什么**：文本编码、续写标签、因果注意力、RoPE 和 K/V 分组。
- **本章新增什么**：先接注意力残差，再逐步补上归一化与前馈层，组成 Decoder 块。
- **最短阅读顺序**：在 `model.py` 找到合头后的 `context`，把它和 `token_vectors` 相加，再用 `main.py` 运行。

## 10｜LoRA 低秩适配与参数冻结

对应分支 `10_lora_freezing`，继承第 09 章 `995e932`。

- **继承了什么**：MiniLM、已保存的 SFT 推理包、训练与验证语料、逐 token 生成。
- **本章新增什么**：冻结基座，只优化 `q_proj` 的 rank-1 A、B 共 8 个元素。适配器保存目标层、rank、alpha、基座文件指纹和 A、B，回读后核对 logits。
- **最短阅读顺序**：`lora.py` 的原投影与低秩支路 → `lora_demo.py` 的冻结、训练和回读 → `infer.py` 的适配器加载。

```bash
.venv/bin/python lora_demo.py --run-dir runs/learning-10-lora
.venv/bin/python infer.py "你 爱" --adapter runs/learning-10-lora/adapter.pt
```

CPU 默认 20 步实测，训练 loss 从 0.428881 降到 0.336491。冻结参数逐元素一致，加载适配器前后的训练批次 logits 逐元素一致。固定验证集完整命中为 0/2 → 0/2。

第 09 章的训练入口保存在 `train_sft.py`，沿用原来的参数调用。实验目录使用 `runs/learning-*`，每次运行选择一个新目录。

## 11｜DPO 偏好优化与参考模型

对应分支 `11_dpo_reference`，继承已验收的第 10 章。

- **继承了什么**：MiniLM、模型包加载与导出、续写标签及 PAD 遮罩。
- **本章新增什么**：同一提示配 `chosen` 和 `rejected`，分别计算策略模型与冻结参考模型的回答 log 概率之和。训练用两组偏好差之差构造 DPO loss。
- **最短阅读顺序**：`corpus/preferences.jsonl` 的两对回答 → `scoring.py` 的下一词对齐、回答 mask 与 log 概率 → `dpo_train.py` 的四个分数、冻结参考与更新。

```bash
.venv/bin/python dpo_train.py --run-dir runs/learning-11-dpo
.venv/bin/python infer.py "你 爱" --model-path runs/learning-11-dpo/model.pt
```

默认 CPU 30 步，平均相对偏好差从 0 升到 1.383971，DPO loss 从 0.693147 降到 0.626356。参考权重、分数和重载 logits 均逐元素核对。输出目录包含策略 `model.pt`、`reference.pt` 和记录两对回答前后分数的 `report.json`。

算法来源见 [DPO 原论文](https://arxiv.org/abs/2305.18290)。

## 12｜PPO、GRPO 与奖励机制

对应分支 `12_ppo_grpo_rewards`，继承已验收的第 11 章。

- **继承了什么**：MiniLM 推理包、下一 token 对齐、回答位置的 log 概率和固定参考模型。
- **本章新增什么**：每题从当前策略采样多条回答，完整序列与标准答案一致时奖励为 1。PPO 用独立价值网络估计生成前缀的预期回报，GRPO 用同题采样回答的组内奖励计算优势。两条路径都固定采样时的 log 概率，多轮更新时裁剪新旧策略的概率比，并记录实际梯度和参考策略 KL。
- **最短阅读顺序**：`rl_rollout.py` 的采样与奖励 → `rl_train.py` 的 PPO/GRPO 优势 → 同一脚本中的概率比与参数更新 → `report.json` 的每条采样和各轮指标。

```bash
.venv/bin/python rl_train.py --algorithm ppo --run-dir runs/learning-12-ppo
.venv/bin/python rl_train.py --algorithm grpo --run-dir runs/learning-12-grpo
.venv/bin/python infer.py "你 爱" --model-path runs/learning-12-grpo/model.pt --kv-cache
```

两种算法默认从同一个仓库自带的 SFT 推理包开始，固定种子和采样规格，便于对照。也可以通过 `--model-path` 显式选择第 11 章导出的策略。默认每题 8 条回答，每批采样后更新 4 轮。PPO 把终止奖励用作每个生成动作的回报，GRPO 给组内奖励完全相同的回答分配零优势。每个目录包含可直接推理的 `model.pt` 和 `report.json`，PPO 还保存 `critic.pt`。

CPU 默认两轮实测，每轮各采样 24 条回答。PPO 命中 7/24、6/24，策略与价值网络均更新。GRPO 命中 7/24、7/24，策略参数也发生更新。两条路径的参考模型均保持冻结，导出模型的重载 logits 逐元素一致。采样命中用于核对奖励计算和更新过程。

算法来源见 [PPO 原论文](https://arxiv.org/abs/1707.06347) 和 [DeepSeekMath 的 GRPO](https://arxiv.org/abs/2402.03300)。

## 13｜MoE、训练工程与独立结业

对应分支 `13_moe_engineering_graduation`，继承已验收的第 12 章。

- **继承了什么**：MiniLM 的注意力、RoPE、GQA、KV cache、SwiGLU 前馈层、训练语料和模型包。已有的监督训练、LoRA、DPO 和 PPO/GRPO 脚本可以继续运行。
- **本章新增什么**：把一个 SwiGLU 换为多个专家。router 给每个有效 token 打分，只执行该 token 选中的 Top-K 专家，再按权重合并输出。训练把多块 micro-batch 的梯度按整次更新的监督 token 数累积，最后一块照常结算。
- **最短阅读顺序**：`model.py` 中 FFN 的进入位置 → `moe.py` 中的路由矩阵、Top-K 和加权汇合 → `moe_train.py` 的累积和模型回读 → `report.json` 的首个 token 路由、参数统计和梯度对照。

```bash
.venv/bin/python moe_train.py --run-dir runs/learning-13-moe
.venv/bin/python infer.py "你 爱" --model-path runs/learning-13-moe/model.pt --kv-cache
```

默认从仓库自带的 SFT 推理包复制 SwiGLU。token 的隐藏维度仍为 4，每个专家沿用原前馈层的 96 个参数。3 个专家共 288 个参数，router 的 `[3, 4]` 权重另占 12 个，加上其余模块的 96 个，MoE 共 396 个参数。每 token 只调用 2 个专家，执行其中 192 个专家参数，另有 router 和共享模块。报告中的激活参数量用于说明计算路径，实际速度还取决于专家宽度、派发和硬件。

默认实测完成 2 次优化器更新，监督 token 数分别为 12 和 6。对照实验将三个样本分成监督 token 数为 12、6 的两块，逐块反传和合成整批反传的交叉熵梯度最大绝对差约为 `5.96e-8`。负载均衡项使用各小批次的路由统计，梯度对照只比较交叉熵。保存和重载后 logits 逐元素一致。

结业验收可以只改 `--micro-batch-size 2`，换一个输出目录。先预测 3 条样本会分成几块、触发几次优化器更新，再用报告里的 `supervised_tokens_per_micro_batch` 和 `updates` 核对。需要回顾训练恢复时，用第 08、09 章保留下来的 `train_sft.py`。

稀疏专家的工程背景见 [DeepSpeed-MoE 论文](https://arxiv.org/abs/2201.05596)。

## 14｜把 MiniLM 封成 HTTP 服务

对应分支 `14_serve_minilm`，继承第 13 章的 `8220bee`。

- **继承了什么**：课程模型包加载器、MiniLM 和带 KV cache 的 `generate_completion()`。
- **本章新增什么**：`serve.py` 启动时加载一次权重，每次 HTTP 请求把一条用户消息交给原来的生成循环，再返回文本和结束原因。
- **最短阅读顺序**：`serve.py` 的 `lifespan()` → `ChatRequest` → `chat_completions()` 中的 `generate_completion()` → 返回体里的 `choices`。

在第一个终端启动服务。默认使用课程自带的推理包，也可以用 `--model-path` 加载第 13 章导出的 MoE 模型包。

```bash
.venv/bin/python serve.py
```

在第二个终端对照两种调用方式。

```bash
.venv/bin/python infer.py "你 爱" --kv-cache
curl -sS 'http://127.0.0.1:8000/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{"model":"minilm","messages":[{"role":"user","content":"你 爱"}],"max_tokens":6}'
```

读取 HTTP 响应的 `choices[0].message.content`，它和命令行输出相同。课程用空格切词，示例里的 `你 爱` 有一个空格。HTTP 文本保留课程输出里的 `<eos>`，此时 `finish_reason` 为 `stop`。

保持服务进程运行，再发一次请求，观察两次请求共用一次“模型已加载”日志。模型由进程共享，每次调用 `generate_completion()` 自己从 `past_kv = None` 开始。首版每次只执行一个生成调用。

练习时只改 `max_tokens` 为 `1`。先预测还会生成哪些 token，以及 `finish_reason` 会变成什么，再重发请求验证。

启动加载使用 [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/)。

## 15｜Java 客户端接入 MiniLM 和真实模型

对应分支 `15_java_model_client`，继承第 14 章的 HTTP 接口。

- **继承了什么**：`POST /v1/chat/completions`、`model`、`messages` 和 `max_tokens` 请求字段，以及 `choices` 响应。
- **本章新增什么**：一个 Java 17 命令行客户端。用 Jackson 序列化请求，用 JDK 的 `HttpClient` 发送，再读取第一条回答的 `message.content` 和 `finish_reason`。
- **最短阅读顺序**：`java-client` 中 `ChatClient.java` 的 `body` → `HttpRequest` → `client.send()` → `choices[0]`。

先在第 14 章的终端保持模型服务运行。

```bash
.venv/bin/python serve.py
```

在第 15 章目录用 Java 复现上节课 `max_tokens=1` 的请求。四个参数依次是服务地址、模型名、提示词、新 token 上限。

```bash
mvn -q -f java-client/pom.xml compile exec:java \
  -Dexec.args='http://127.0.0.1:8000 minilm "你 爱" 1'
```

预期打印 `<think>` 和 `finish_reason=length`。把最后一个参数改为 `6`，就能看到完整回答和 `finish_reason=stop`。

再开一个终端，用 llama.cpp 启动 Qwen。`--alias qwen-local` 给服务里的模型起一个固定名字。首次启动会下载官方约 491 MB 的 `Q4_K_M` 文件。

```bash
llama serve -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --no-mmproj \
  --host 127.0.0.1 --port 8080 --alias qwen-local --ctx-size 1024 --parallel 1 --temp 0
```

用同一个客户端和相同的提示词重发请求，只换地址和模型名。

```bash
mvn -q -f java-client/pom.xml compile exec:java \
  -Dexec.args='http://127.0.0.1:8080 qwen-local "你 爱" 1'
```

验收看 Java 是否仍能按原来的 JSON 路径取到结果。两个模型的词表和权重不同，实际生成的文字由各自的模型决定。也可以给 Qwen 发送一个完整问题，适当提高 `max_tokens` 后观察一段回答。

本机使用官方 Qwen2.5-0.5B-Instruct 的 Q4_K_M 权重，下载后核对 SHA-256。同样发 `你 爱` 且 `max_tokens=1`，MiniLM 实测返回 `<think>`，Qwen 实测返回 `我`，两边的结束原因都是 `length`。Qwen 对 `用中文简短问候我。` 的实测回答是 `你好！`，结束原因是 `stop`。 [官方 GGUF 权重](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf)

相关说明见 [JDK HttpClient](https://docs.oracle.com/en/java/javase/17/docs/api/java.net.http/java/net/http/HttpClient.html) 和 [llama.cpp HTTP API](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)。

## 16｜用 SSE 逐 token 返回

对应分支 `16_sse_streaming`，继承第 15 章的 MiniLM HTTP 服务和 Java 客户端。

- **继承了什么**：同一个 `POST /v1/chat/completions`、请求字段、生成循环和每次生成自己的 KV cache。
- **本节新增什么**：请求加 `"stream": true` 后，`iter_completion()` 每算出一个 token 就 `yield`。服务把它写成一个 SSE 事件，Java 读到完整事件后打印该段文字。
- **最短阅读顺序**：`generation.py` 的 `yield next_id` → `serve.py` 的 `stream_completion()` → `ChatClient.java` 中的流读取与打印。

先在第 16 章目录开启服务。

```bash
.venv/bin/python serve.py
```

在另一个终端先查看原始 SSE。

```bash
curl -sSN 'http://127.0.0.1:8000/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{"model":"minilm","messages":[{"role":"user","content":"你 爱"}],"max_tokens":6,"stream":true}'
```

每条事件以 `data:` 开头，以空行结束。文字增量在 `choices[0].delta.content`。保留各段开头的空格，合起来与第 15 章的完整回答一致。生成结束时，服务先发带 `finish_reason` 的事件，再发 `data: [DONE]`。

再用 Java 复现，把 `--stream` 放在第五个参数。

```bash
mvn -q -f java-client/pom.xml compile exec:java \
  -Dexec.args='http://127.0.0.1:8000 minilm "你 爱" 6 --stream'
```

`past_kv` 是生成器内部的局部变量，每次调用都从 `None` 开始。每个请求自己的生成器在两次 `yield` 之间保留它。服务只在取下一个 token 时获取模型锁，向客户端发事件时已经释放锁。

本机实测生成 6 个 token 时，SSE 文字拼接与普通 JSON、命令行输出一致。另用测试中的暂停点在第一段之后拦住生成，确认 Java 已打印第一段，再让服务继续生成。

**练习**：把 `max_tokens` 从 `6` 改成 `1`。数一数有文字的事件，再核对最后的 `finish_reason`。

相关说明见 [SSE 事件格式](https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation) 和 [StreamingResponse](https://starlette.dev/responses/#streamingresponse)。
