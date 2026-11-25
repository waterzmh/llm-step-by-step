# 手敲小模型资源

## Knowledge

- [torch.tensor，PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.tensor.html)：构造输入张量，查data与dtype参数。
- [Tensor.shape，PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.shape.html)：读取各轴长度，用于本步批次和序列的解释。

- [nn.Embedding，PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Embedding.html)：创建8行、每行4个数的可训练表，并按现有输入ID取行。

- [nn.Linear，PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html)：理解Q/K/V投影中输入、输出维度及权重矩阵。

- [softmax，PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.softmax.html)：沿key位置归一化分数，每行权重和为1。

- [nn.Module，PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Module.html)：模型基类、子层登记、forward调用及参数收集。

- [torch.argmax，PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.argmax.html)：取词表分数最大值对应的编号。

- [torch.no_grad，PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.no_grad.html)：在单token预测时关闭此次计算的梯度记录。

## Gaps

- 后续遇到新的调用时再补对应一手资料。
