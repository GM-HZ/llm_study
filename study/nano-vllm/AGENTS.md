# nano-vLLM

[课程](docs/README.md)与源码对照阅读。保留[许可](LICENSE)与来源，固定上游版本和改写差异尚需核实，不假定本目录是完整原版镜像。

完整推理面向 NVIDIA CUDA，MPS 不能直接运行。[model_runner.py](nanovllm/engine/model_runner.py) 设置 CUDA 默认设备，使用 NCCL 和可选 CUDA Graph。[attention.py](nanovllm/layers/attention.py) 依赖 Triton 和 flash_attn。以上是源码证据，运行结果需另验。

- CPU 可做独立数学、调度或缓存参考。ROCm 未验证，HIP 复用 cuda:N 不保证内核和通信兼容。
- 新增设备支持时，在目标硬件核验 prefill/decode、PagedAttention、KV cache、连续批处理、张量并行、图执行、采样与数值一致性。记录模型、精度、依赖版本、首 token 延迟、逐 token 延迟、吞吐与内存。保留专用路径，不预建后端层。
