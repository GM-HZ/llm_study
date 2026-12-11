# 第12章：参数初始化与 Next Token Prediction 预训练

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

从随机初始化学习条件分布是基础模型形成的过程。小模型训练跑通和大规模语言能力形成是不同目标。

前置知识：模型、Loss、优化器、Dataset。

## 2. 直觉、数学与手算

最大似然目标 L=−Σ_t log pθ(x_{t+1}|x_{≤t})/N_valid。均匀词表 V=6400 时参考 CE≈ln6400≈8.76；真实初始化不必均匀。Dense 预训练粗略算量 C≈6ND（这里 N 为参数、D 为 token 数，不同于 hidden D）。

## 3. 从手算到具体实现

配套源码：[pretraining.py](../../examples/pretraining.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 最大似然与实际 token 预算

因果模型把序列联合概率拆为 p(x₀,…,x_T)=p(x₀)∏p(x_t|x_<t)，对观测数据最大化 log likelihood，等价最小化负对数概率。训练中每个当前位置预测下一 ID，labels 不提前 shift。

教学固定序列 [1,3,4,5,6,2] 重复2行；B=2,T=6，每步计算12个输入 token，10个 next-token 有效目标。24步共288输入 token、240监督目标；这是反复使用同样两条序列，不是240个独立文本。若均匀 V=16，CE≈ln16=2.772589；实际 TinyLM 的 tied embedding 初始化可能不是均匀输出，不能写固定初始 loss。

```python
model, training_losses = train_tiny(24)
first_loss: float = training_losses[0]
last_loss: float = training_losses[-1]
```

train_tiny 从随机初始化创建真实教学 Transformer，执行 AdamW；lab12 报告实际 token 预算。真正的数据/权重流程可用现有 `tools.run_stage pretrain` 的小 JSONL，from_weight=none。独立语料评估见第24章；真实训练不为跑通一次就要求下载大规模数据。

## 4. 真实源码定位

- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：init_model：from_weight=none 不加载已有权重。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：配置、训练循环与保存。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindForCausalLM.__init__ / post_init。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

注意随机 seed、初始化方差、权重绑定与精度。数据 token 预算决定训练资源，不能只用 epoch 衡量；短序列 padding 还会浪费计算。先用几十条数据验证 CE 下降、参数更新、loss finite，再扩大数据。真正效果要看独立验证集，而不是训练集过拟合。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 12
```

完整实现：[examples/pretraining.py](../../examples/pretraining.py) 中的 `lab12`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab12 完整训练独立 TinyLM；真实 stage pretrain 用固定词表与合成 JSONL，从 none 权重开始生成 .pth。

## 7. 专家进阶与独立练习

固定模型改 token 数、固定 token 改参数量；记录 loss、tokens/s、FLOPs、有效监督 token 与 wall time。

**练习与答案。** B=4,T=128、1000个满 batch 且没有 padding，输入 token=512000，有效预测目标=508000。若同一序列重复，不能称全部为独立 token。验收：解释 likelihood 到 CE 的等价、初始化、训练 token 与学习能力的区别。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
