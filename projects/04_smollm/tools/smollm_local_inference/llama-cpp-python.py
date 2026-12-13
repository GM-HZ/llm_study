# STUDY: 本地 GGUF 推理示例。加载量化 checkpoint，对原始提示做 completion，结果包含 echo 的 prompt 和生成文本。
from llama_cpp import Llama

llm = Llama.from_pretrained(
    repo_id="HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF",
    filename="*q4_k_m.gguf",
    verbose=False
)

# STUDY: 最多生成 32 token，若先匹配到 stop 字符串则结束。生成由 llama.cpp backend 执行。
output = llm(
      "Q: Name the planets in the solar system? A: ", # Prompt
      max_tokens=32, # Generate up to 32 tokens, set to None to generate up to the end of the context window
      stop=["Q:", "\n"], # Stop generating just before the model would generate a new question
      echo=True # Echo the prompt back in the output
) # Generate a completion, can also call create_completion

print(output)