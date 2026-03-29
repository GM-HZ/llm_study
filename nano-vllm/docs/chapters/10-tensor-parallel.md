# 第10章 张量并行：多 GPU 协同推理

## 学习主题

在前面的章节中，我们已经学习了单 GPU 上的 LLM 推理优化技术，包括 KV Cache、Paged Attention、Flash Attention 等。但是，当模型参数量达到数十亿甚至上千亿时，单张 GPU 的显存已经无法容纳整个模型。这时，我们需要将模型分布到多个 GPU 上进行并行计算。

### 为什么需要多 GPU

以 Llama-2-70B 为例：
- 参数量：70B（700亿）
- FP16 精度下模型大小：70B × 2 bytes = 140GB
- 即使是 A100 80GB 显存，也无法完全加载

解决方案：
- **模型并行**：将模型参数切分到多个 GPU
- **数据并行**：每个 GPU 复制完整模型，处理不同数据（训练常用）
- **流水线并行**：将模型层分布到多个 GPU
- **张量并行**：将单个层的矩阵运算切分到多个 GPU

### 张量并行 vs 流水线并行

#### 张量并行（Tensor Parallelism）
- **核心思想**：将单个层的矩阵乘法拆分到多个 GPU，每个 GPU 计算部分结果后通信合并
- **特点**：
  - 每个层都参与并行
  - 通信频繁（每个层都需要 AllReduce/AllGather）
  - 适合层数较少但参数巨大的模型
  - 适合单机多卡（NVLink 高带宽）

#### 流水线并行（Pipeline Parallelism）
- **核心思想**：将模型的不同层分布到不同 GPU，形成流水线
- **特点**：
  - 不同 GPU 处理不同的层
  - 通信较少（只在层间传递激活值）
  - 存在气泡（bubble）问题
  - 适合层数很多但单层参数不大的模型

### Java 类比理解

#### 张量并行 ≈ Fork/Join 框架
```java
// Fork/Join 将大任务拆分到多个线程并行计算
class MatrixMultiplyTask extends RecursiveTask<Matrix> {
    Matrix multiply(Matrix A, Matrix B) {
        // 将矩阵 A 按列拆分到多个线程
        // 每个线程计算部分结果
        // 最后通过 join 合并所有部分结果
    }
}
```

张量并行类似：
- 将权重矩阵按列或行拆分到多个 GPU
- 每个 GPU 计算部分结果
- 通过 AllGather/AllReduce 通信合并

#### 流水线并行 ≈ CompletableFuture 链式调用
```java
CompletableFuture
    .supplyAsync(() -> layer1(input))      // GPU 0 处理第 1 层
    .thenApplyAsync(result -> layer2(result))  // GPU 1 处理第 2 层
    .thenApplyAsync(result -> layer3(result))  // GPU 2 处理第 3 层
    .thenAccept(finalResult -> output(finalResult));
```

流水线并行类似：
- GPU 0 处理前几层，将激活值传递给 GPU 1
- GPU 1 处理中间层，传递给 GPU 2
- GPU 2 处理后几层，输出最终结果

## 张量并行原理

张量并行的核心是将矩阵乘法拆分到多个 GPU。我们以线性层 `Y = XW` 为例，其中：
- `X`: 输入矩阵，形状 `[batch_size, input_size]`
- `W`: 权重矩阵，形状 `[input_size, output_size]`
- `Y`: 输出矩阵，形状 `[batch_size, output_size]`

### Column Parallel（列并行）

按列切分权重矩阵 `W`，每个 GPU 存储部分列：

```
权重矩阵 W（input_size × output_size）切分到 2 个 GPU：

GPU 0:                    GPU 1:
┌─────┬─────┬─────┐      ┌─────┬─────┬─────┐
│ w00 │ w01 │ w02 │      │ w03 │ w04 │ w05 │
│ w10 │ w11 │ w12 │      │ w13 │ w14 │ w15 │
│ w20 │ w21 │ w22 │      │ w23 │ w24 │ w25 │
└─────┴─────┴─────┘      └─────┴─────┴─────┘
  output_size/2           output_size/2

计算过程：
输入 X (batch_size × input_size)

GPU 0: Y0 = X × W0 (batch_size × output_size/2)
GPU 1: Y1 = X × W1 (batch_size × output_size/2)

最后 AllGather 合并：
Y = [Y0 | Y1] (batch_size × output_size)
```

**特点**：
- 每个 GPU 计算输出的一部分
- 输入 `X` 需要复制到所有 GPU（或通过广播）
- 输出需要 AllGather 通信
- 适合输出维度大的场景（如 QKV 投影）

### Row Parallel（行并行）

按行切分权重矩阵 `W`，每个 GPU 存储部分行：

```
权重矩阵 W（input_size × output_size）切分到 2 个 GPU：

GPU 0:                    GPU 1:
┌─────┬─────┬─────┐      ┌─────┬─────┬─────┐
│ w00 │ w01 │ w02 │      │ w30 │ w31 │ w32 │
│ w10 │ w11 │ w12 │      │ w40 │ w41 │ w42 │
│ w20 │ w21 │ w22 │      │ w50 │ w51 │ w52 │
└─────┴─────┴─────┘      └─────┴─────┴─────┘
  input_size/2            input_size/2

计算过程：
输入 X 按列切分：

GPU 0: X0 = X[:, 0:input_size/2]
GPU 1: X1 = X[:, input_size/2:]

计算：
GPU 0: Y0 = X0 × W0 (batch_size × output_size)
GPU 1: Y1 = X1 × W1 (batch_size × output_size)

最后 AllReduce 求和：
Y = Y0 + Y1 (batch_size × output_size)
```

**特点**：
- 输入 `X` 需要按列切分到不同 GPU
- 每个 GPU 计算完整输出
- 输出需要 AllReduce 求和通信
- 适合输入维度大的场景（如 Output 投影）

### 通信操作对比

| 操作 | Column Parallel | Row Parallel |
|------|----------------|--------------|
| 输入 | 广播到所有 GPU | 按列切分 |
| 输出 | AllGather | AllReduce |
| 通信量 | O(output_size) | O(output_size) |
| 典型用途 | QKV、Gate/Up 投影 | Output、Down 投影 |

## nanovllm 中的张量并行实现

nanovllm 实现了完整的张量并行支持，主要涉及以下模块：

### 1. linear.py：ColumnParallelLinear 和 RowParallelLinear

```python
class ColumnParallelLinear(nn.Module):
    """列并行线性层"""
    def __init__(self, input_size, output_size, world_size):
        # 将 output_size 按 world_size 切分
        self.output_size_per_partition = output_size // world_size
        
        # 每个GPU只存储 output_size // world_size 列的权重
        self.weight = Parameter(torch.empty(
            self.output_size_per_partition,  # 切分后的输出维度
            input_size
        ))
    
    def forward(self, x):
        # 每个 GPU 计算部分输出
        output = F.linear(x, self.weight)
        
        # AllGather 合并所有 GPU 的输出
        # output 从 [batch, output_size/world_size] 变为 [batch, output_size]
        output = all_gather(output)
        return output

class RowParallelLinear(nn.Module):
    """行并行线性层"""
    def __init__(self, input_size, output_size, world_size):
        # 将 input_size 按 world_size 切分
        self.input_size_per_partition = input_size // world_size
        
        # 每个GPU只存储 input_size // world_size 行的权重
        self.weight = Parameter(torch.empty(
            output_size,
            self.input_size_per_partition  # 切分后的输入维度
        ))
    
    def forward(self, x):
        # 每个 GPU 计算完整输出
        output = F.linear(x, self.weight)
        
        # AllReduce 求和所有 GPU 的输出
        dist.all_reduce(output, op=dist.ReduceOp.SUM)
        return output
```

**关键代码解析**：

```python
# ColumnParallelLinear：按列切分权重
self.weight = Parameter(torch.empty(output_size // world_size, input_size))
# 权重形状：[output_size/world_size, input_size]
# 每个GPU负责计算 output_size/world_size 个输出特征

# RowParallelLinear：按行切分权重
self.weight = Parameter(torch.empty(output_size, input_size // world_size))
# 权重形状：[output_size, input_size/world_size]
# 每个GPU负责处理 input_size/world_size 个输入特征
```

### 2. model_runner.py：多进程初始化

```python
import torch.distributed as dist

def initialize_model_parallel(tensor_parallel_size):
    """初始化张量并行"""
    
    # 初始化进程组
    dist.init_process_group(
        backend='nccl',  # NVIDIA GPU 通信后端
        init_method='env://'
    )
    
    # 获取全局信息
    world_size = dist.get_world_size()  # 总 GPU 数量
    rank = dist.get_rank()              # 当前进程的 GPU ID
    
    # 每个 GPU 进程加载模型的对应分片
    model = load_model(
        tensor_parallel_size=tensor_parallel_size,
        rank=rank,
        world_size=world_size
    )
    
    return model, rank, world_size
```

**概念说明**：
- `world_size`：参与并行的总 GPU 数量（如 2、4、8）
- `rank`：当前 GPU 的编号（0 到 world_size-1）
- 每个进程绑定一个 GPU，加载对应的模型分片

### 3. qwen3.py：在模型中的应用

#### Qwen3Attention 中的并行

```python
class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_idx):
        self.qkv_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=config.num_attention_heads * config.head_dim * 3,  # Q, K, V
            world_size=config.tensor_parallel_size
        )
        
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * config.head_dim,
            output_size=config.hidden_size,
            world_size=config.tensor_parallel_size
        )
```

**设计理由**：
- `qkv_proj` 使用 ColumnParallelLinear：QKV 投影的输出维度大（3 × hidden_size），按列切分可以平衡计算负载
- `o_proj` 使用 RowParallelLinear：Output 投影的输入维度大（多个 head 的输出），按行切分后 AllReduce 合并

#### Qwen3MLP 中的并行

```python
class Qwen3MLP(nn.Module):
    def __init__(self, config):
        self.gate_up_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=config.intermediate_size * 2,  # Gate 和 Up
            world_size=config.tensor_parallel_size
        )
        
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            world_size=config.tensor_parallel_size
        )
```

**设计理由**：
- `gate_up_proj` 使用 ColumnParallelLinear：Gate 和 Up 投影的输出维度大（2 × intermediate_size）
- `down_proj` 使用 RowParallelLinear：Down 投影的输入维度大（intermediate_size）

### 4. AllReduce 通信实现

```python
# linear.py 中的 RowParallelLinear.forward
def forward(self, x):
    output = F.linear(x, self.weight)
    
    # AllReduce：将所有 GPU 的输出求和
    # 每个 GPU 的 output 形状相同，求和后得到最终结果
    dist.all_reduce(output, op=dist.ReduceOp.SUM)
    
    return output
```

**通信开销分析**：
- 通信量：与张量大小成正比（`batch_size × output_size`）
- 通信延迟：与 GPU 间带宽成反比
- NVLink 带宽：~300-600 GB/s（单机内）
- PCIe 带宽：~32 GB/s（跨机）

**优化策略**：
- 优先使用单机多卡（NVLink 高带宽）
- 减少跨机张量并行（流水线并行更适合跨机）
- 使用梯度累积减少通信频率（训练场景）

## tensor_parallel_size 配置

### config.py 中的配置

```python
class ModelConfig:
    def __init__(self):
        self.hidden_size = 4096
        self.num_attention_heads = 32
        self.num_kv_heads = 32
        self.intermediate_size = 11008
        
        # 张量并行大小，默认为 1（单卡）
        self.tensor_parallel_size = 1
```

### 启用多卡推理

```python
# 单卡推理（默认）
config = ModelConfig()
config.tensor_parallel_size = 1

# 双卡推理
config.tensor_parallel_size = 2

# 四卡推理
config.tensor_parallel_size = 4

# 八卡推理
config.tensor_parallel_size = 8
```

### 约束条件

`tensor_parallel_size` 必须能整除以下参数：
- `num_attention_heads`：注意力头数
- `num_kv_heads`：KV 缓存头数
- `intermediate_size`：MLP 中间维度

**示例**：
```python
# 正确配置
num_attention_heads = 32
tensor_parallel_size = 2  # 32 % 2 == 0 ✓
tensor_parallel_size = 4  # 32 % 4 == 0 ✓
tensor_parallel_size = 8  # 32 % 8 == 0 ✓

# 错误配置
tensor_parallel_size = 3  # 32 % 3 != 0 ✗
tensor_parallel_size = 5  # 32 % 5 != 0 ✗
```

## Hands-on Demo：双卡推理

### 启动命令

```bash
# 设置环境变量（2 卡）
export CUDA_VISIBLE_DEVICES=0,1
export WORLD_SIZE=2
export RANK=0  # GPU 0 进程
export MASTER_ADDR=localhost
export MASTER_PORT=29500

# 启动 GPU 0 进程
python -m torch.distributed.launch \
    --nproc_per_node=2 \
    --master_port=29500 \
    example.py \
    --model-path /path/to/model \
    --tensor-parallel-size 2
```

### 代码示例

```python
# example.py
import torch
import torch.distributed as dist
from nanovllm import LLM, SamplingParams

def main():
    # 初始化分布式环境
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    # 每个 GPU 绑定对应的设备
    torch.cuda.set_device(rank)
    
    # 创建 LLM 实例（自动识别 tensor_parallel_size）
    llm = LLM(
        model="/path/to/model",
        tensor_parallel_size=world_size,  # 2
        gpu_memory_utilization=0.9
    )
    
    # 只在 rank 0 上执行推理
    if rank == 0:
        prompts = ["你好，请介绍一下自己。"]
        sampling_params = SamplingParams(temperature=0.7, max_tokens=100)
        
        outputs = llm.generate(prompts, sampling_params)
        for output in outputs:
            print(f"Prompt: {output.prompt}")
            print(f"Generated: {output.outputs[0].text}\n")
    
    # 清理
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

### 预期输出

```
GPU 0: Loading model shard 0/2 (50% parameters)
GPU 1: Loading model shard 1/2 (50% parameters)
GPU 0: Model loaded successfully
GPU 1: Model loaded successfully
GPU 0: Starting inference...
Prompt: 你好，请介绍一下自己。
Generated: 我是 Qwen，一个由阿里巴巴达摩院开发的大语言模型...
```

## 深入学习

### 推荐阅读

1. **Megatron-LM 论文**（张量并行的开创性工作）
   - 论文：Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism
   - 链接：https://arxiv.org/abs/1909.08053
   - 核心贡献：首次系统性地提出张量并行方法，支持数千亿参数模型训练

2. **NCCL 文档**（NVIDIA 集合通信库）
   - 官方文档：https://docs.nvidia.com/deeplearning/nccl/
   - 关键 API：`all_reduce`、`all_gather`、`broadcast`
   - 性能优化：Ring-AllReduce、Tree-AllReduce

3. **DeepSpeed 论文**（混合并行）
   - 论文：ZeRO: Memory Optimizations for Large-Scale Deep Learning
   - 链接：https://arxiv.org/abs/1910.02054
   - 核心贡献：结合张量并行、流水线并行和数据并行

### 相关章节

- **第 6 章：Paged Attention** - 了解如何高效管理 KV Cache
- **第 8 章：Flash Attention** - 了解如何优化注意力计算
- **第 11 章：模型架构** - 了解完整的模型设计

## 总结

本章介绍了张量并行的原理和实现：

1. **为什么需要张量并行**：大模型单卡显存不足
2. **张量并行 vs 流水线并行**：不同的并行策略适用场景
3. **Column Parallel 和 Row Parallel**：两种核心的矩阵切分方式
4. **nanovllm 实现**：linear.py、model_runner.py、qwen3.py 中的具体代码
5. **AllReduce 通信**：GPU 间通信的开销和优化
6. **tensor_parallel_size 配置**：如何启用多卡推理

张量并行是现代大模型推理的核心技术之一，它让我们能够在单机多卡上高效运行数十亿参数的模型。在下一章中，我们将学习完整的模型架构设计。

---

[⬅️ 上一章：CUDA Graph加速](./09-cuda-graph.md) | [📖 目录](../README.md) | [➡️ 下一章：模型架构与权重加载](./11-model-architecture.md)
