"""第01–24章统一教学实验。

定位：用 CPU/小张量验证训练核心数学，再对应 study/ 的真实实现。
内部顺序：基础计算→数据→微型 GQA Transformer→训练→后训练→评测。
所有实验使用合成数据、固定 seed、FP32 CPU；不下载权重、不调用外部工具。
简化实现不声称等价原版 MiniMind（真实路径见 examples/minimind_smoke.py）。
运行：python -m examples.course_labs --chapter 1 或 --all。
"""
import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path
import tempfile
import torch
from torch import nn
from torch.nn import functional as F


# 第01章基础算子：后续预训练、CE 与 SFT 实验复用同一 loss 实现。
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


def lab01():
    """第01章：张量拆头、缩放点积、标签移位与一次 SGD 更新。

    输入合成张量 x [B=1,T=3,D=8]，H=2、Dh=4；
    验证 head/token 布局与手算点积，再使用独立 4×4 bigram 参数表
    检查 CE、被忽略目标的梯度和固定样本 loss 的下降。
    返回可 JSON 序列化的 shape 和标量，非完整 Transformer。
    """
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    q = split_heads(x, 2)
    assert tuple(q.shape) == (1, 2, 3, 4)
    # 第2个 token 的第2个 head 对应原 D 轴后4个特征。
    torch.testing.assert_close(q[0, 1, 1], x[0, 1, 4:])
    scores = attention_scores(q, q)
    assert tuple(scores.shape) == (1, 2, 3, 3)
    # 独立手算：Dh=2，Q=[1,2]，K=[[3,4],[5,6]]。
    # 沿特征轴收缩，得到两个缩放点积 11/sqrt(2), 17/sqrt(2)。
    small_q = torch.tensor([[[[1., 2.]]]])
    small_k = torch.tensor([[[[3., 4.], [5., 6.]]]])
    torch.testing.assert_close(
        attention_scores(small_q, small_k),
        torch.tensor([[[[11., 17.]]]]) / math.sqrt(2),
    )
    # [B=1,T=4,V=4] 零 logits；shift 后有效目标数为2。
    logits = torch.zeros(1, 4, 4, requires_grad=True)
    labels = torch.tensor([[0, 1, 2, -100]], dtype=torch.long)
    ce = next_token_loss(logits, labels)
    torch.testing.assert_close(ce, torch.tensor(math.log(4)))
    ce.backward()
    # 对一个有效位置，梯度为 (p-one_hot)/2；被忽略和末位梯度为0。
    torch.testing.assert_close(logits.grad[0, 0], torch.tensor([.125, -.375, .125, .125]))
    torch.testing.assert_close(logits.grad[0, 2:], torch.zeros(2, 4))
    before, after = train_one_step()
    assert abs(before - math.log(4)) < 1e-6 and after < before
    return {
        "input_shape": list(x.shape), "heads_shape": list(q.shape),
        "scores_shape": list(scores.shape), "loss_before": before,
        "loss_after": after, "supervised_targets": 2,
    }


def finite_step(model, optimizer, loss):
    """标量 loss→反传→更新；检查 loss/梯度有限，返回更新前 loss（Python float）。"""
    optimizer.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss")
    loss.backward()
    for param in model.parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise FloatingPointError("non-finite gradient")
    optimizer.step()
    return float(loss.detach())


def lab02():
    """链式法则：y=(wx+b)^2，三个标量的手算梯度与 autograd 对照。"""
    w = torch.tensor(2., requires_grad=True)
    x, b = torch.tensor(3.), torch.tensor(1., requires_grad=True)
    u = w*x+b
    u.retain_grad()
    y = u.square()
    y.backward()
    # dy/du=14，du/dw=3，du/db=1；梯度沿计算图反向传播。
    torch.testing.assert_close(w.grad, torch.tensor(42.))
    torch.testing.assert_close(b.grad, torch.tensor(14.))
    torch.testing.assert_close(u.grad, torch.tensor(14.))
    return {"loss": float(y.detach()), "dw": w.grad.item(), "db": b.grad.item()}


def lab03():
    """SGD 与 AdamW：一维参数首次更新、warmup/余弦调度。"""
    w = nn.Parameter(torch.tensor(2.))
    opt = torch.optim.SGD([w], lr=.1)
    finite_step(nn.ParameterList([w]), opt, (w-1).square())
    torch.testing.assert_close(w, torch.tensor(1.8))
    a = nn.Parameter(torch.tensor(2.))
    adam = torch.optim.AdamW([a], lr=.1, betas=(.9,.999), eps=1e-8, weight_decay=.1)
    finite_step(nn.ParameterList([a]), adam, (a-1).square())
    # 首步 bias-corrected m_hat=2,v_hat=4；解耦衰减 2*.99，再减 .1。
    torch.testing.assert_close(a, torch.tensor(1.88))
    schedule = [0.1 + .45*(1+math.cos(math.pi*i/4)) for i in range(5)]
    assert schedule[0] == 1 and abs(schedule[-1]-.1) < 1e-7
    return {"sgd": w.item(), "adamw": a.item(), "lr_factors": schedule}


def lab04():
    """精度与显存：验证 FP16 范围溢出；显示 dtype 的实际元素字节数。"""
    x = torch.tensor([1e5], dtype=torch.float32)
    # FP16 最大有限数65504，float32→half 先溢出，再转回不会恢复。
    half = x.to(torch.float16)
    assert torch.isinf(half).all()
    assert torch.isfinite(x.to(torch.bfloat16)).all()
    # BF16 指数范围较大，但尾数精度低；不推断 GPU 吞吐。
    return {str(t): {"bytes": torch.empty(1,dtype=t).element_size(),
                     "max": torch.finfo(t).max}
            for t in (torch.float32,torch.float16,torch.bfloat16)}


def bpe_merge(corpus, rounds=4):
    """字符级简化 BPE：str list→token list，统计相邻 pair 后逐轮合并。

    返回合并规则及分词后的语料；无梯度。真实 MiniMind 用 byte-level BPE，
    这里仅演示频次、确定性 tie-break 和非重叠合并。
    """
    words = [list(s) for s in corpus]
    merges = []
    for _ in range(rounds):
        counts = Counter((a,b) for w in words for a,b in zip(w,w[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p],p))
        merges.append(pair)
        result=[]
        for w in words:
            merged=[]; i=0
            while i < len(w):
                if i+1<len(w) and (w[i],w[i+1])==pair:
                    merged.append(w[i]+w[i+1]); i+=2
                else:
                    merged.append(w[i]); i+=1
            result.append(merged)
        words=result
    return merges,words


def lab05():
    """BPE 合并保留文本、减少 token 数；不是重新训练上游词表。"""
    corpus=["low","lower","low","lowest"]
    rules,tokens=bpe_merge(corpus,2)
    assert rules[0]==("l","o")
    assert ["".join(t) for t in tokens]==corpus
    assert sum(map(len,tokens))<sum(map(len,corpus))
    return {"merges":rules,"tokens":tokens}


def lab06():
    """数据配比与 batch：按 token 长度统计来源，右 pad 与 -100 label 对齐。"""
    rows=[("web",[1,4,2]),("code",[1,5,6,2]),("web",[1,7,2])]
    tokens=Counter()
    for source,ids in rows:
        tokens[source]+=len(ids)
    # [B=3,T=4]；0=pad，不改变输入 ID；只遮蔽 pad 标签。
    batch=torch.tensor([ids+[0]*(4-len(ids)) for _,ids in rows])
    labels=batch.masked_fill(batch==0,-100)
    assert batch.shape==(3,4) and (labels[:,1:]!=-100).sum().item()==7
    return {"source_token_counts":dict(tokens),"ids":batch.tolist(),"labels":labels.tolist()}


def rope(x, positions):
    """RoPE 教学版，x [B,H,T,Dh]，positions [T]，输出同形。

    Dh 为偶数；按前半/后半配对（与 MiniMind rotate_half 语义一致）。
    用 FP32 角度表与旋转，再转原 dtype；不含 YaRN。
    """
    dh=x.shape[-1]
    if dh%2 or len(positions)!=x.shape[-2]:
        raise ValueError("even head_dim and matching positions required")
    inv=10000.**(-torch.arange(0,dh,2,device=x.device,dtype=torch.float32)/dh)
    # [T] outer [Dh/2]→[T,Dh/2]；cat 两半得到 [T,Dh]，广播 B/H。
    angles=torch.outer(positions.to(device=x.device,dtype=torch.float32),inv)
    a=torch.cat([angles,angles],dim=-1)
    left,right=x.float().chunk(2,dim=-1)
    rot=torch.cat([-right,left],dim=-1)
    return (x.float()*a.cos()+rot*a.sin()).to(x.dtype)


def lab07():
    """Embedding 查表、重复 ID 梯度累计与 RoPE 范数保持。"""
    e=nn.Embedding(8,4)
    ids=torch.tensor([[2,2,3]])
    emb=e(ids)
    assert emb.shape==(1,3,4)
    emb.sum().backward()
    # ID2 出现两次，梯度在同一词表行累加，不是两份参数。
    torch.testing.assert_close(e.weight.grad[2],torch.full((4,),2.))
    q=emb.detach().unsqueeze(1)  # [1,3,4]→[1,1,3,4]，插 head 轴。
    r=rope(q,torch.arange(3))
    torch.testing.assert_close(q.norm(dim=-1),r.norm(dim=-1))
    torch.testing.assert_close(q[:,:,0],r[:,:,0])
    return {"embedding_shape":list(emb.shape),"rope_shape":list(r.shape)}


def gqa(q,k,v,past=0):
    """显式 GQA causal attention。

    q [B,Hq,T,Dh], k/v [B,Hkv,Tk,Dh]，Tk=past+T；返回 [B,Hq,T,Dh]。
    仅连续未 padding 的因果序列；FP32 score，沿 key 轴 softmax。
    算量 O(B*Hq*T*Tk*Dh)，显式 scores 空间 O(B*Hq*T*Tk)。
    """
    b,h,t,d=q.shape
    hk,tk=k.shape[1:3]
    if k.shape!=v.shape or h%hk or tk!=past+t:
        raise ValueError("invalid GQA/cache dimensions")
    # [B,Hkv,Tk,Dh]→[B,Hq,Tk,Dh]，每个 KV head 连续重复 h/hk 次。
    k=k.repeat_interleave(h//hk,dim=1)
    v=v.repeat_interleave(h//hk,dim=1)
    # 收缩 Dh → [B,Hq,T,Tk]。
    score=q.float()@k.float().transpose(-1,-2)/math.sqrt(d)
    # query 绝对位置 past+i；mask [T,Tk] 广播 B/H，True 表示不可见。
    future=torch.arange(tk,device=q.device)[None,:] > (past+torch.arange(t,device=q.device))[:,None]
    weights=score.masked_fill(future,float("-inf")).softmax(-1)
    return (weights@v.float()).to(q.dtype)


def lab08():
    """对比一次性 attention 与历史 cache 后最后一个 token 的输出。"""
    q=torch.randn(1,4,4,4)
    k=torch.randn(1,2,4,4); v=torch.randn_like(k)
    full=gqa(q,k,v)
    # decode T=1,S=3，仍可访问全部4个 KV。
    last=gqa(q[:,:,-1:,:],k,v,past=3)
    torch.testing.assert_close(last,full[:,:,-1:,:])
    altered=v.clone(); altered[:,:,-1,:]+=10
    torch.testing.assert_close(gqa(q,k,altered)[:,:,:-1],full[:,:,:-1])
    return {"full":list(full.shape),"decode":list(last.shape)}


class RMS(nn.Module):
    """参考 RMSNorm：[...,D]→同形；最后轴均方根，FP32 计算。"""
    def __init__(self,d,eps=1e-6):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(d))
        self.eps=eps
    def forward(self,x):
        xf=x.float()
        # mean(...,keepdim=True) [...,1]，沿 D 广播。
        return (xf*torch.rsqrt(xf.square().mean(-1,keepdim=True)+self.eps)*self.weight).to(x.dtype)


class SwiGLU(nn.Module):
    """两个上投影 [...,D]→[...,I]，逐元素门控后 down→[...,D]。"""
    def __init__(self,d,i):
        super().__init__()
        self.gate=nn.Linear(d,i,bias=False)
        self.up=nn.Linear(d,i,bias=False)
        self.down=nn.Linear(i,d,bias=False)
    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))


def lab09():
    """RMSNorm 数学手算、SwiGLU 形状和有限梯度。"""
    x=torch.tensor([[3.,4.]],requires_grad=True)
    norm=RMS(2,eps=0)
    torch.testing.assert_close(norm(x),x/math.sqrt(12.5))
    ff=SwiGLU(2,6)
    y=ff(norm(x))
    assert y.shape==x.shape
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ff.parameters())
    return {"input":list(x.shape),"ffn_output":list(y.shape)}


class TinyBlock(nn.Module):
    """独立 decoder 教学层（非上游源码）：pre-norm→GQA+RoPE→残差→SwiGLU→残差。

    [B,T,D]→[B,T,D]，Hq=4,Hkv=2,Dh=D/4，Dh 必须偶数。
    不包含上游 Q/K norm、dropout、YaRN、MoE 与持久 KV cache。
    """
    def __init__(self,d=32):
        super().__init__()
        assert d%8==0
        self.d=d; self.dh=d//4
        self.n1=RMS(d); self.n2=RMS(d)
        self.q=nn.Linear(d,d,bias=False)
        self.k=nn.Linear(d,d//2,bias=False)
        self.v=nn.Linear(d,d//2,bias=False)
        self.o=nn.Linear(d,d,bias=False)
        self.ff=SwiGLU(d,d*2)
    def forward(self,x):
        b,t,d=x.shape
        z=self.n1(x)
        # 投影后拆最后轴再 transpose: [B,T,H,Dh]→[B,H,T,Dh]。
        q=self.q(z).reshape(b,t,4,self.dh).transpose(1,2)
        k=self.k(z).reshape(b,t,2,self.dh).transpose(1,2)
        v=self.v(z).reshape(b,t,2,self.dh).transpose(1,2)
        pos=torch.arange(t,device=x.device)
        a=gqa(rope(q,pos),rope(k,pos),v)
        # [B,4,T,Dh]→[B,T,4,Dh]→[B,T,D]；保持 token 轴。
        x=x+self.o(a.transpose(1,2).reshape(b,t,d))
        return x+self.ff(self.n2(x))


class TinyLM(nn.Module):
    """从零初始化的独立语言模型：Embedding→decoder→norm→tied LM head。

    IDs [B,T] int64→logits [B,T,V]，默认 V=16,D=32,L=2；
    不依赖 Transformers。训练 loss 由 next_token_loss 独立计算。
    """
    def __init__(self,vocab=16,d=32,layers=2):
        super().__init__()
        self.embed=nn.Embedding(vocab,d)
        self.layers=nn.ModuleList([TinyBlock(d) for _ in range(layers)])
        self.norm=RMS(d)
    def forward(self,ids):
        x=self.embed(ids)
        for layer in self.layers:
            x=layer(x)
        # tied weight [V,D]；F.linear 等价 x@W^T→[B,T,V]。
        return F.linear(self.norm(x),self.embed.weight)


def lab10():
    """完整 tiny decoder forward，未来 token 修改不影响更早 logits。"""
    m=TinyLM()
    ids=torch.tensor([[1,3,4,2]])
    changed=ids.clone(); changed[0,-1]=8
    a,b=m(ids),m(changed)
    assert a.shape==(1,4,16)
    torch.testing.assert_close(a[:,:-1],b[:,:-1])
    return {"params":sum(p.numel() for p in m.parameters()),"logits":list(a.shape)}


def sparse_moe(x,gate,experts,k=2):
    """Top-k 教学 MoE：x [N,D]，gate [N,E]；expert 输入/输出 [Ni,D]。

    归一化 top-k（k>=2），索引路由离散、权重可微；返回 y [N,D] 与辅助 loss。
    不实现上游 top1 straight-through、DDP 空专家零依赖或高效 expert parallel。
    """
    e=len(experts)
    if not 2<=k<=e:
        raise ValueError("teaching example requires 2<=k<=E")
    scores=gate(x).softmax(-1)
    weights,indices=scores.topk(k,dim=-1)
    # [N,K]/[N,1]；选中概率总和归一化。
    weights=weights/weights.sum(-1,keepdim=True)
    y=torch.zeros_like(x)
    for i,expert in enumerate(experts):
        rows,slots=torch.where(indices==i)
        if rows.numel():
            # rows [Ni]，expert(x[rows]) [Ni,D]×weight [Ni,1]；按 token 累加。
            y=y.index_add(0,rows,expert(x[rows])*weights[rows,slots,None])
    load=F.one_hot(indices,e).float().mean((0,1))
    aux=e*(load*scores.mean(0)).sum()
    return y,aux


def lab11():
    """MoE 路由与辅助 loss：验证输出形状及 gate 梯度存在。"""
    x=torch.randn(6,4)
    gate=nn.Linear(4,3,bias=False)
    experts=nn.ModuleList([nn.Linear(4,4,bias=False) for _ in range(3)])
    y,aux=sparse_moe(x,gate,experts)
    (y.square().mean()+.01*aux).backward()
    assert y.shape==x.shape and torch.isfinite(gate.weight.grad).all()
    return {"shape":list(y.shape),"aux":aux.item()}


def train_tiny(steps=24):
    """固定合成序列上随机初始化 TinyLM 并做 AdamW；返回 model、loss 序列。

    目标是验证小样本过拟合，不代表语言能力。B=2,T=6,V=16；FP32 CPU。
    """
    model=TinyLM()
    opt=torch.optim.AdamW(model.parameters(),lr=.01)
    ids=torch.tensor([[1,3,4,5,6,2],[1,3,4,5,6,2]])
    losses=[]
    for _ in range(steps):
        losses.append(finite_step(model,opt,next_token_loss(model(ids),ids)))
    return model,losses


def lab12():
    """随机初始化→forward→loss→backward→AdamW，观察固定训练 loss。"""
    model,losses=train_tiny()
    assert losses[-1]<losses[0]
    return {"parameters":sum(p.numel() for p in model.parameters()),"first":losses[0],"last":losses[-1]}


def lab13():
    """Next-token CE：检验 padding/-100 梯度为0，并对照 ln(V)。"""
    z=torch.zeros(1,4,4,requires_grad=True)
    labels=torch.tensor([[0,1,-100,2]])
    loss=next_token_loss(z,labels)
    loss.backward()
    torch.testing.assert_close(loss,torch.tensor(math.log(4)))
    torch.testing.assert_close(z.grad[0,1],torch.zeros(4))
    torch.testing.assert_close(z.grad[0,3],torch.zeros(4))
    return {"ce":loss.item(),"supervised_targets":2}


def lab14():
    """最小 trainer：先验证 lr 调度，再检查更新次数、loss 与数值有限。"""
    m=TinyLM(layers=1); opt=torch.optim.AdamW(m.parameters(),lr=.005)
    ids=torch.tensor([[1,4,5,2]])
    schedule=[]; losses=[]
    for step in range(1,9):
        lr=.005*(step/2 if step<=2 else .1+.45*(1+math.cos(math.pi*(step-2)/6)))
        opt.param_groups[0]["lr"]=lr
        schedule.append(lr)
        losses.append(finite_step(m,opt,next_token_loss(m(ids),ids)))
    assert len(losses)==8 and losses[-1]<losses[0]
    return {"updates":8,"lr":schedule,"first":losses[0],"last":losses[-1]}


def lab15():
    """梯度累积等价性：全 batch mean 与两个等大小 microbatch/2。"""
    a=nn.Linear(2,1,bias=False); b=copy.deepcopy(a)
    x=torch.tensor([[1.,2.],[3.,4.],[2.,1.],[4.,3.]])
    y=torch.tensor([[1.],[2.],[1.],[2.]])
    F.mse_loss(a(x),y).backward()
    # 等大小、等有效元素、无 dropout：分两段各除2后累加梯度。
    for xx,yy in zip(x.chunk(2),y.chunk(2)):
        (F.mse_loss(b(xx),yy)/2).backward()
    torch.testing.assert_close(a.weight.grad,b.weight.grad)
    return {"global_batch":4,"micro_batch":2,"accum_steps":2}


def lab16():
    """可信本地 checkpoint：保存 model/AdamW/RNG/step，恢复后下一更新一致。"""
    a=nn.Linear(3,2); opt=torch.optim.AdamW(a.parameters(),lr=.01)
    def update(m,o):
        # 随机数据迫使恢复 RNG 才能复现下一个 batch。
        x=torch.randn(2,3); y=torch.randn(2,2)
        return finite_step(m,o,F.mse_loss(m(x),y))
    update(a,opt)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"resume.pt"
        torch.save({"model":a.state_dict(),"optimizer":opt.state_dict(),"rng":torch.get_rng_state(),"step":1},path)
        expected=update(a,opt)
        b=nn.Linear(3,2); ob=torch.optim.AdamW(b.parameters(),lr=.01)
        ck=torch.load(path,map_location="cpu",weights_only=True)
        b.load_state_dict(ck["model"]); ob.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        restored=update(b,ob)
        assert expected==restored
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p,q,rtol=0,atol=0)
    return {"resume_step":ck["step"],"next_loss":restored}


def lab17():
    """SFT mask：用户/角色 token 保留为上下文，只有 assistant 目标贡献 CE。"""
    ids=torch.tensor([[1,4,5,6,7,2,0]])
    # 0/1/2 号位置模拟 prompt，位置3起为 assistant 内容，EOS 也监督。
    labels=ids.clone(); labels[:,:3]=-100; labels[:,-1]=-100
    z=torch.zeros(1,7,16,requires_grad=True)
    loss=next_token_loss(z,labels); loss.backward()
    # logits 第2位置预测第3个 token；shift 后监督位置 2,3,4。
    torch.testing.assert_close(z.grad[0,:2],torch.zeros(2,16))
    torch.testing.assert_close(z.grad[0,5:],torch.zeros(2,16))
    assert (labels[:,1:]!=-100).sum()==3
    return {"labels":labels.tolist(),"ce":loss.item()}


def lab18():
    """LoRA：冻结 W [O,I]；A [r,I], B [O,r]；验证合并公式和冻结梯度。"""
    base=nn.Linear(4,3,bias=False).requires_grad_(False)
    a=nn.Linear(4,2,bias=False); b=nn.Linear(2,3,bias=False)
    nn.init.zeros_(b.weight)
    x=torch.randn(5,4); scale=2.
    torch.testing.assert_close(base(x)+scale*b(a(x)),base(x))
    opt=torch.optim.AdamW([*a.parameters(),*b.parameters()],lr=.01)
    loss=(base(x)+scale*b(a(x))).square().mean()
    opt.zero_grad(); loss.backward(); opt.step()
    assert base.weight.grad is None
    # [O,r]@[r,I]→[O,I]，加到基础 W；推理只需一次 Linear。
    merged=base.weight+scale*(b.weight@a.weight)
    torch.testing.assert_close(F.linear(x,merged),base(x)+scale*b(a(x)),rtol=1e-5,atol=1e-6)
    return {"base":base.weight.numel(),"adapter":a.weight.numel()+b.weight.numel()}


def dpo(policy,ref,mask,beta=.1):
    """policy/ref logp [2B,T]，mask [2B,T]；前半 chosen 后半 rejected。

    返回 -log sigmoid(beta*(Δlogπ-Δlogref)) 的偏好对均值。
    reference 固定，序列 logp 沿 T 求和。
    """
    p=(policy*mask).sum(-1); r=(ref.detach()*mask).sum(-1)
    pc,pr=p.chunk(2); rc,rr=r.chunk(2)
    return -F.logsigmoid(beta*((pc-pr)-(rc-rr))).mean()


def lab19():
    """DPO 初始 ln2；偏好差方向正确，reference 无梯度。"""
    p=torch.full((2,2),-1.,requires_grad=True)
    ref=p.detach().clone(); mask=torch.ones_like(p)
    loss=dpo(p,ref,mask); loss.backward()
    torch.testing.assert_close(loss,torch.tensor(math.log(2)))
    assert (p.grad[0]<0).all() and (p.grad[1]>0).all()
    return {"loss":loss.item(),"chosen_grad":p.grad[0].tolist(),"rejected_grad":p.grad[1].tolist()}


def grouped_advantages(reward):
    """reward [B,G]→同形相对优势；组内标准差采用 population 方差。"""
    return (reward-reward.mean(-1,keepdim=True))/(reward.std(-1,unbiased=False,keepdim=True)+1e-4)


def policy_loss(logp,old,ref,adv,mask,kind="grpo",eps=.2,beta=.1):
    """简化 GRPO/CISPO：logp/old/ref [N,R]，adv [N]，mask [N,R]。

    old/ref/adv 固定；每 completion 有效 token 平均，再对有效行平均。
    GRPO clip surrogate，CISPO 只裁 ratio 上界并 detach。
    """
    ratio=(logp-old.detach()).exp()
    delta=ref.detach()-logp
    kl=delta.exp()-delta-1
    a=adv.detach()[:,None]  # [N]→[N,1]，广播 R 轴。
    if kind=="grpo":
        surrogate=torch.minimum(ratio*a,ratio.clamp(1-eps,1+eps)*a)
    elif kind=="cispo":
        surrogate=ratio.clamp(max=5.).detach()*a*logp
    else:
        raise ValueError(kind)
    counts=mask.sum(-1)
    valid=counts>0
    if not valid.any():
        raise ValueError("empty completion batch")
    return (((-surrogate+beta*kl)*mask).sum(-1)[valid]/counts[valid]).mean()


def gae(rewards,values,gamma=.99,lam=.95):
    """单条无 padding 轨迹 [R] 的 GAE，终止处下一价值为0，返回 [R]。"""
    out=torch.zeros_like(values)
    carry=values.new_zeros(())
    for t in range(len(values)-1,-1,-1):
        nv=values[t+1] if t+1<len(values) else 0.
        delta=rewards[t]+gamma*nv-values[t]
        carry=delta+gamma*lam*carry
        out[t]=carry
    return out


def lab20():
    """PPO GAE 手算、clip surrogate、GRPO/CISPO 有限梯度。"""
    a=gae(torch.tensor([0.,1.]),torch.zeros(2),gamma=1,lam=1)
    torch.testing.assert_close(a,torch.ones(2))
    ratio=torch.tensor([1.5,.5]); advantage=torch.tensor([1.,-1.])
    torch.testing.assert_close(torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage),torch.tensor([1.2,-.8]))
    adv=grouped_advantages(torch.tensor([[1.,3.],[2.,2.]])).flatten()
    torch.testing.assert_close(adv[:2],torch.tensor([-1.,1.]),atol=2e-4,rtol=0)
    old=torch.full((4,2),-1.); ref=old.clone(); mask=torch.ones_like(old)
    results={}
    for kind in ("grpo","cispo"):
        cur=old.clone().requires_grad_()
        loss=policy_loss(cur,old,ref,adv,mask,kind)
        loss.backward()
        assert torch.isfinite(cur.grad).all() and cur.grad[1,0]<0
        results[kind]=loss.item()
    return results


def call_add(raw):
    """只接受 JSON 对象{name:'add',arguments:{a:int,b:int}}；不执行任意代码。"""
    obj=json.loads(raw)
    if not isinstance(obj,dict) or obj.get("name")!="add":
        raise ValueError("unknown tool")
    a=obj.get("arguments")
    if not isinstance(a,dict) or set(a)!={"a","b"} or any(type(a[k]) is not int for k in a):
        raise ValueError("invalid arguments")
    if any(abs(a[k])>10**6 for k in a):
        raise ValueError("argument out of range")
    return {"result":a["a"]+a["b"]}


def lab21():
    """结构化 tool call：schema/参数校验、执行结果；工具与模型文本分离。"""
    assert call_add('{"name":"add","arguments":{"a":2,"b":3}}')=={"result":5}
    for raw in ('{"name":"unknown"}','{"name":"add","arguments":{"a":true,"b":1}}'):
        try:
            call_add(raw)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid tool call accepted")
    return {"valid_result":5,"rejected_cases":2}


def lab22():
    """Agentic RL 最小受控轨迹：动作→工具观察→答案→奖励→policy 更新。

    这里使用固定候选和可训练 logp，验证动作 mask/reward 数学；
    不是模型实际多轮 rollout，真实入口为 study/trainer/train_agent.py。
    """
    result=call_add('{"name":"add","arguments":{"a":2,"b":3}}')
    answers=[str(result["result"]),"6"]
    reward=torch.tensor([[float(ans=="5") for ans in answers]])
    adv=grouped_advantages(reward).flatten()
    old=torch.full((2,3),-1.)
    p=nn.Parameter(old.clone())
    # token 1 模拟环境 observation，不是 policy action；梯度必须为0。
    mask=torch.tensor([[1.,0.,1.],[1.,0.,1.]])
    opt=torch.optim.SGD([p],lr=.1)
    loss=policy_loss(p,old,old,adv,mask)
    finite_step(nn.ParameterList([p]),opt,loss)
    torch.testing.assert_close(p.grad[:,1],torch.zeros(2))
    assert p[0,0]>old[0,0] and p[1,0]<old[1,0]
    return {"reward":reward.tolist(),"action_mask":mask.tolist(),"logp_after":p.detach().tolist()}


def lab23():
    """蒸馏 KL：教师/学生同词表 [N,V]；教师 detach，温度平方补偿。"""
    teacher=torch.tensor([[2.,0.,-1.]],requires_grad=True)
    student=torch.zeros_like(teacher,requires_grad=True)
    t=2.
    def kl(z):
        return F.kl_div(F.log_softmax(z/t,dim=-1),
                        F.softmax(teacher.detach()/t,dim=-1),reduction="batchmean")*t*t
    torch.testing.assert_close(kl(teacher.detach()),torch.tensor(0.),atol=1e-6,rtol=0)
    before=kl(student); before.backward()
    assert teacher.grad is None and student.grad[0,0]<0
    with torch.no_grad():
        after=kl(student-.5*student.grad)
    assert after<before
    return {"kl_before":before.item(),"kl_after":after.item()}


def lab24():
    """端到端小模型：从零训练→greedy decode→评估 CE→简单对称 int8 权重误差。

    量化仅演示 quantize/dequantize，不声称有真实 INT8 kernel 加速。
    """
    model,losses=train_tiny(32); model.eval()
    ids=torch.tensor([[1,3]])
    with torch.no_grad():
        for _ in range(4):
            # [B,T,V] 最后一位置→[B,V]→argmax [B,1]，追加序列轴。
            token=model(ids)[:,-1,:].argmax(-1,keepdim=True)
            ids=torch.cat([ids,token],dim=1)
        w=model.embed.weight
        scale=w.abs().max().clamp_min(1e-8)/127
        quant=(w/scale).round().clamp(-127,127).to(torch.int8)
        restored=quant.float()*scale
        error=(restored-w).abs().max()
        assert error<=scale/2+1e-6
    return {"train_loss_first":losses[0],"train_loss_last":losses[-1],
            "generated":ids.tolist(),"int8_max_error":error.item()}


LABS={i:globals()[f"lab{i:02d}"] for i in range(1,25)}


def run_chapter(chapter):
    """固定 CPU seed，执行指定章节的确定性不变量检查，返回可 JSON 化结果。"""
    torch.manual_seed(42)
    return LABS[chapter]()


def main():
    """CLI：明确指定章节或全部，避免无意启动外部训练。"""
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--chapter",type=int,choices=tuple(LABS))
    group.add_argument("--all",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    for chapter in (LABS if args.all else [args.chapter]):
        print(f"chapter {chapter:02d}: {json.dumps(run_chapter(chapter),ensure_ascii=False)}")


if __name__=="__main__":
    main()
