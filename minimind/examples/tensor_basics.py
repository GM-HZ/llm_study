"""第01章：张量维度与 next-token loss 的 CPU 教学实验。

定位：在阅读 MiniMind Attention.forward / MiniMindForCausalLM.forward 前，
独立验证拆 head、矩阵乘法、标签移位、loss、backward 和参数更新。
流程：拆分 head -> 点积 -> 小型 bigram 模型 -> loss -> SGD。
仅依赖 PyTorch；不是完整 Transformer，也不复现 MiniMind 的训练效果。
运行：在 minimind/ 下执行 python -m examples.tensor_basics。
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """[B,T,D] -> [B,H,T,Dh]，B 批大小、T 序列长度、D 隐藏维。

    H=heads，Dh=D/H；D 必须是 H 的整数倍（D % H == 0）。输入浮点 tensor；返回同 dtype/device。
    reshape 可能复制非连续输入；transpose 通常返回共享存储的非连续视图。
    不修改 x，梯度可通过两种变换传回；仅重排元素，不执行数学投影。
    """
    if x.ndim != 3 or heads <= 0 or x.shape[-1] % heads:
        raise ValueError('expected [B,T,D] with D divisible by positive H')
    b, t, d = x.shape
    # [B,T,D] -> [B,T,H,Dh]：D 中连续的特征划分给不同 head。
    # 这里保持 token 次序，不可直接 reshape 为 [B,H,T,Dh]。
    # transpose 交换 T 与 H，让每个 head 的 token 序列一起参与矩阵乘法。
    return x.reshape(b, t, heads, d // heads).transpose(1, 2)


def attention_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """标准等 head 数注意力的缩放点积，不含 mask/softmax。

    q: [B,H,Tq,Dh]；k: [B,H,Tk,Dh]；B/H/Dh、device 必须一致。
    返回 FP32 [B,H,Tq,Tk]。计算 O(B*H*Tq*Tk*Dh)，显式 scores
    占 O(B*H*Tq*Tk) 空间；转换精度可能产生拷贝，不是 fused kernel。
    """
    if (q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2]
            or q.shape[-1] != k.shape[-1] or q.shape[-1] == 0
            or q.device != k.device):
        raise ValueError('incompatible Q/K shapes or devices')
    # [B,H,Tq,Dh] @ [B,H,Dh,Tk] -> [B,H,Tq,Tk]。
    # 收缩 Dh：s[b,h,i,j] = sum_d q[b,h,i,d]*k[b,h,j,d]/sqrt(Dh)。
    # 教学版在点积前提升到 FP32，降低低精度溢出风险。
    return (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])


def next_token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """计算 next-token 交叉熵，复现上游标签对齐原则。

    logits: [B,T,V] 浮点分数；labels: [B,T] int64，V 为词表大小。
    labels 是未移位的 token ID，-100 代表不参与 loss；同一 device，T>=2。
    返回 FP32 标量，按有效目标 token 数求均值，梯度流向 logits。
    所有目标被忽略时显式报错，避免 mean reduction 产生 NaN。
    """
    if (logits.ndim != 3 or labels.shape != logits.shape[:2]
            or logits.shape[1] < 2 or labels.dtype != torch.long
            or labels.device != logits.device):
        raise ValueError('expected logits [B,T,V], int64 labels [B,T], T>=2')
    # 位置 t 的输出预测位置 t+1；只移位一次。
    # [B,T,V] -> [B,T-1,V]；[B,T] -> [B,T-1]。
    # flatten 合并 B/T 供 cross_entropy 使用；reshape 可能因切片而复制。
    pred = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
    target = labels[:, 1:].reshape(-1)
    # 这是小型教学代码的检查；在 GPU 热路径中 Python bool 会同步设备。
    if not (target != -100).any():
        raise ValueError('no supervised next-token targets')
    # 内部使用稳定 log-softmax；类别轴 V 被归约，忽略 -100。
    return F.cross_entropy(pred, target, ignore_index=-100)


def train_one_step() -> tuple[float, float]:
    """在 CPU 上对零初始化 bigram 表做一步 SGD，返回更新前后 loss。

    nn.Embedding(4,4) 充当 4×4 的条件 logits 表：输入 ID 索引一行。
    这不是 MiniMind 的参数初始化策略；使用零初值是为便于手算。
    固定样本，无随机训练数据；本函数不下载数据、不写入 checkpoint。
    """
    model = nn.Embedding(4, 4)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    # [B=1,T=4]，最后的 token 仅作为被忽略的目标，不参与 CE。
    ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    labels = torch.tensor([[0, 1, 2, -100]], dtype=torch.long)
    optimizer.zero_grad(set_to_none=True)
    # embedding 查表 [1,4] -> [1,4,4]；每行四个词的未归一化分数。
    loss = next_token_loss(model(ids), labels)
    before = loss.item()
    loss.backward()  # 自动微分把 CE 梯度累积到被使用的 embedding 行。
    optimizer.step()  # SGD: W <- W - lr * grad；不通过此更新反向传播。
    with torch.no_grad():
        after = next_token_loss(model(ids), labels).item()
    return before, after


if __name__ == '__main__':
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    q = split_heads(x, 2)
    print('input:', tuple(x.shape), 'heads:', tuple(q.shape))
    print('scores:', tuple(attention_scores(q, q).shape))
    before, after = train_one_step()
    print(f'loss: {before:.6f} -> {after:.6f} (one SGD step)')
