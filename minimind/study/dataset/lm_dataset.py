# STUDY: 教学注释版；仅增加标记注释，不修改上游执行语句。
# STUDY: 上游 jingyaogong/minimind @ 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98，Apache-2.0；见 ../LICENSE。
# STUDY: 数据入口：JSONL→tokenizer/chat template→输入 ID/标签/mask 或 RL prompt。Pretrain/SFT 由模型内部 shift；DPO 由 Dataset 显式 shift，不能混用。所有 ID/label 默认 int64 CPU；DataLoader 叠加 B 轴。截断、pad、assistant mask 和工具 schema 必须与固定 tokenizer 一致。
from torch.utils.data import Dataset
import torch
import json
import os
import random
from datasets import load_dataset, Features, Sequence, Value
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# STUDY: 对非 tool-use 会话概率性补 system；可能改变随机状态，不能把增强后的样本当原始文本。
def pre_processing_chat(conversations, add_system_ratio=0.2):
    # tool use 数据完整保留不做处理
    if any(conv.get('tools') for conv in conversations): return conversations

    SYSTEM_PROMPTS = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是minimind，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是minimind，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are minimind, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are minimind, a small but useful language model."
    ]
    # 概率性添加system
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

# STUDY: 按概率去掉空 think 标记；DPO chosen/rejected 应使用相同随机决定，避免模板差异成为偏好捷径。
def post_processing_chat(prompt_content, empty_think_ratio=0.2, remove_empty_think=None):
    # 以80%概率移除空思考标签
    if '<think>\n\n</think>\n\n' in prompt_content:
        if remove_empty_think is None:
            # STUDY: 同一随机决定用于两个候选，减少数据处理偏差。
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content

# STUDY: text 字段→定长 [T] input_ids/labels；BOS/EOS/pad，pad 标签 -100。
class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset('json', data_files=data_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        # STUDY: 文本最多编码 T-2 个 token，为 BOS/EOS 留出空间；需 T>=2。
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False, max_length=self.max_length - 2, truncation=True).input_ids
        # STUDY: 拼接特殊 token，序列仍未 shift。
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        # STUDY: 右 padding 到 T，使 batch 能直接 stack；pad id 不是训练目标。
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        # STUDY: 复制存储，修改 labels 不影响模型输入。
        labels = input_ids.clone()
        # STUDY: 同形布尔 mask [T]，-100 由 CE 忽略；模型内部将 labels[1:] 与 logits[:-1] 对齐。
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels


# STUDY: 结构化 conversations → chat template → assistant 监督区域。用户/system prompt 作为上下文，不直接计 CE。
class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # STUDY: 显式字段定义约束 JSON 数据 schema；reasoning/tools/tool_calls 可空但须类型兼容。
        features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string')}]})
        self.samples = load_dataset('json', data_files=jsonl_path, split='train', features=features)
        # STUDY: assistant 起始标记由 tokenizer 编码成 token 序列，不能假定单 ID。
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    # STUDY: 将 role/content 等映射为 tokenizer 模板文本；RLAIF 的同名方法移除最后回答并打开生成 prompt，详见对应类。
    def create_chat_prompt(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools
        )

    # STUDY: 输入定长 ID 列表 [T]，输出 [T]；默认 -100，仅 assistant 回答及结束标记位置改成原 ID。
    def generate_labels(self, input_ids):
        # STUDY: 先全忽略，避免 user/system 文字被误当监督目标。
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            # STUDY: 搜索 assistant 开始 token 模式；需要模板/特殊 token 一致；同样逻辑用于 DPO mask。
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # STUDY: 监督回答及 EOS，截断在 max_length；缺失 EOS 的截断样本需检查 padding 和有效目标。
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    # STUDY: 只在 assistant 区保留 token ID；移位在模型 forward 中完成。
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        sample = self.samples[index]
        conversations = pre_processing_chat(sample['conversations'])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        # STUDY: 模板文本→ID 后截断，可能截掉 assistant 目标；训练前检查有效标签数。
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        # STUDY: 保持 [T] 对齐；CE 再 shift 一次。
        labels = self.generate_labels(input_ids)
        # # === 调试打印 ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


# STUDY: 每条 chosen/rejected 同 prompt 偏好对；分别模板化、截断/pad、显式 shift，返回 6 个 [T-1] tensor。
class DPODataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=4096):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        # STUDY: assistant 起始标记由 tokenizer 编码成 token 序列，不能假定单 ID。
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        self.samples = load_dataset('json', data_files=file_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        chosen = sample['chosen']  # 是一个 list，里面包含若干 {role, content}
        rejected = sample['rejected']  # 同上
        # STUDY: 偏好好的完整对话，模板应与 rejected 相同。
        chosen_prompt = self.tokenizer.apply_chat_template(
            chosen, tokenize=False, add_generation_prompt=False
        )

        rejected_prompt = self.tokenizer.apply_chat_template(
            rejected, tokenize=False, add_generation_prompt=False
        )
        # STUDY: 同一随机决定用于两个候选，减少数据处理偏差。
        remove_empty_think = random.random() > 0.2
        chosen_prompt = post_processing_chat(chosen_prompt, remove_empty_think=remove_empty_think)
        rejected_prompt = post_processing_chat(rejected_prompt, remove_empty_think=remove_empty_think)
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        chosen_input_ids = chosen_encoding['input_ids']
        # STUDY: [T] 0/1 mask，只有 assistant 位置参与序列 logprob。
        chosen_loss_mask = self.generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)
        # STUDY: [T]→[T-1] 预测输入，DPO trainer 调用 model 不传 labels，避免重复 shift。
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        # STUDY: 目标从位置1开始，[T-1]；gather 需合法词表 ID，不用 -100。
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        # STUDY: 与 y_chosen 同步去掉第一位。
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        # STUDY: rejected 同 chosen 的输入切片。
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        # STUDY: rejected 的下一 token 目标。
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        # STUDY: rejected mask 与目标位置严格对齐。
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    # STUDY: 输入 [T]，输出 [T] 0/1，assistant 区域为1；不同于 CE 的 ignore_index。
    def generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            # STUDY: 搜索 assistant 开始 token 模式；需要模板/特殊 token 一致；同样逻辑用于 DPO mask。
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # STUDY: 监督回答及 EOS，截断在 max_length；缺失 EOS 的截断样本需检查 padding 和有效目标。
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


# STUDY: RL 仅提供 prompt；rollout 由 policy 生成 response，reward model/规则打分。
class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024, thinking_ratio=0.5):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio  # 按概率开启 thinking
        self.samples = load_dataset('json', data_files=jsonl_path, split='train')
        # STUDY: assistant 起始标记由 tokenizer 编码成 token 序列，不能假定单 ID。
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    # STUDY: 将 role/content 等映射为 tokenizer 模板文本；RLAIF 的同名方法移除最后回答并打开生成 prompt，详见对应类。
    def create_chat_prompt(self, conversations):
        conversations = pre_processing_chat(conversations)
        use_thinking = random.random() < self.thinking_ratio
        return self.tokenizer.apply_chat_template(
            # STUDY: 去掉最后 assistant 参考回答，避免生成阶段泄露目标。
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            add_generation_prompt=True
        )
    def __getitem__(self, index):
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': ""
        }

# STUDY: 保存 messages、工具 schema、gt；交互由 train_agent.rollout_single 负责，Dataset 不执行工具。
class AgentRLDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))

    def __len__(self):
        return len(self.samples)

    # STUDY: 取 system.tools，保留上下文但排除最后参考回答；解析 JSON 字符串与对象兼容。
    def parse_conversations(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            messages.append(message)
        return messages[:-1], tools

    def __getitem__(self, index):
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample['conversations'])
        # STUDY: 返回原始结构对象而非定长张量，agent collate_fn 单独处理。
        return {'messages': messages, 'tools': tools, 'gt': sample['gt']}


if __name__ == "__main__":
    pass
