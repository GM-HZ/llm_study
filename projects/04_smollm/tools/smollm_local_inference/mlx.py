# STUDY: Apple MLX 文本推理示例。加载 MLX 格式权重及 tokenizer 后把对话渲染为生成提示。
from mlx_lm import load, generate

model, tokenizer = load("HuggingFaceTB/SmolLM2-1.7B-Instruct-Q8-mlx")

prompt = "Hello"

messages = [{"role": "user", "content": prompt}]
# STUDY: 附加 assistant 开始标记，由 generate 接手续写选择。模板来自同一个 checkpoint 的 tokenizer。
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

response = generate(model, tokenizer, prompt=prompt, verbose=True)
print(response)
