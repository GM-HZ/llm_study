# MiniMind

- `upstream/` 是[固定的 Apache-2.0 文本基线](UPSTREAM.md)，不改动。`study/` 遵循[可逆注释规则](study/AGENTS.md)。教学改写或设备适配放在自主实现中。定位实现看[源码地图](docs/source-map.md)，查调用关系看[架构](docs/architecture.md)与[训练时序](docs/training-sequence.md)，解释 GQA 时按[张量契约](docs/tensor-shapes.md)区分查询头和 KV 头。
- 修改 smoke 依赖须同步 [pyproject.toml](pyproject.toml) 的 smoke extra 与 [requirements-smoke.txt](requirements-smoke.txt)。手装 GPU wheel 后不要直接 `uv sync`，防止替换硬件依赖。使用已激活环境的 python 或确认 uv 选中正确环境后用 `uv run --no-sync`。
- 真实模型 smoke 和 stage runner 保留 --device。透传参数不证明支持，见[设备矩阵](docs/hardware-support.md)。mock reward 仅验证接线。实验记录放 experiments/，重型产物留在本地 runs/。

## CPU 课程

保留 [examples.course_labs](examples/course_labs.py) 的直接导入、lab01–lab24 和 CLI。激活兼容环境后在本目录运行，按需替换章号。课程固定使用 CPU，不接受设备参数。

```bash
python -m examples.course_labs --chapter 1
```

共享逻辑改动选对应的 [tests/](tests/) 回归，完整命令见[本地验证](docs/local-validation.md)。
