# MiniMind 源码学习指南

应用[学习补丁](minimind.patch)后，从本地 `projects/01_minimind/STUDY.md` 开始。下方源码链接指向固定上游版本。分支恢复步骤见[恢复命令](README.md#重克隆后恢复)。

基于 jingyaogong/minimind 的 `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`，沿用 [Apache-2.0](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/LICENSE)。本分支的中文注释来自主仓库 `study/minimind/study/` 的同版本镜像。完整数学推导、手算和设备实测范围见主仓库 `study/minimind/docs/`。

| 学习顺序 | 从哪里读 | 要追踪的数据 |
|---|---|---|
| 词表与样本 | [train_tokenizer.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_tokenizer.py)、[lm_dataset.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/dataset/lm_dataset.py) | 词表和 Chat Template 如何把文本变成 token、目标与忽略位置 |
| 模型与预训练 | [train_pretrain.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_pretrain.py)、[model_minimind.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_minimind.py)、[trainer_utils.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/trainer_utils.py) | token → GQA/MoE 或 dense FFN → logits → 移位交叉熵 → 更新与 checkpoint |
| 指令微调与对齐 | [train_full_sft.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_full_sft.py)、[train_lora.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_lora.py)、[train_dpo.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_dpo.py) | assistant 标签、可训练权重、偏好对与参考模型 |
| 强化学习与蒸馏 | [rollout_engine.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/rollout_engine.py)、[train_grpo.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_grpo.py)、[train_ppo.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_ppo.py)、[train_distillation.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_distillation.py) | 采样响应、逐 token log-prob、奖励、优势和教师 logits |
| 生成与评估 | [eval_llm.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/eval_llm.py)、[eval_toolcall.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/scripts/eval_toolcall.py) | prefill、逐步 decode、KV cache、采样和生成结果 |

```text
train_pretrain.train_epoch → MiniMindForCausalLM.forward → MiniMindModel.forward
    → Decoder blocks → logits / loss → backward → optimizer.step → lm_checkpoint
eval_llm → MiniMindForCausalLM.generate → forward → KV cache → sample → 下一 token
```

阅读 Attention 时先在纸上写出 Hq、Hkv 和 Dh。用长度 3 的输入追踪训练时的全序列因果遮挡，再比较 prefill 后仅输入一个 token 时 cache 序列轴如何增长。实际运行前按上游 README 安装相应依赖，训练数据、checkpoint 和设备由上游入口配置。主仓库的 CPU 实验可用来单步检查张量。
