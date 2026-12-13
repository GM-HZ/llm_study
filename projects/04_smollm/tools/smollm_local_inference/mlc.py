# STUDY: MLC 文本流式推理示例。用 messages 调用引擎，按 delta 追加内容，响应结束后释放引擎。
from mlc_llm import MLCEngine

# Create engine
model = "HF://mlc-ai/SmolLM2-1.7B-Instruct-q0f16-MLC"
engine = MLCEngine(model)

# Run chat completion in OpenAI API.
# STUDY: 每个响应是结果增量；逐块输出而非等待整个回复。
for response in engine.chat.completions.create(
    messages=[{"role": "user", "content": "What is the meaning of life?"}],
    model=model,
    stream=True,
):
    for choice in response.choices:
        print(choice.delta.content, end="", flush=True)
print("\n")

engine.terminate()
