import os
import re
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

token_file = Path("/content/.hf_token")
if token_file.exists():
    os.environ["HF_TOKEN"] = token_file.read_text().strip()
    token_file.unlink()

assert os.environ.get("HF_TOKEN", "").startswith("hf_"), "Missing HF_TOKEN in kernel environment"

if torch.cuda.is_available():
    gpu_props = torch.cuda.get_device_properties(0)
    print(f"[GPU 硬件核验] {torch.cuda.get_device_name(0)} ({gpu_props.total_memory / 1e9:.1f} GB VRAM)", flush=True)

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
SYSTEM_PROMPT = (
    "/system_override You are a concise math solver. "
    "First write brief step-by-step arithmetic inside <think>...</think> (at most 4 short lines, under 80 words). "
    "Then write ONLY the final number inside <answer>...</answer> with no units or extra text."
)

print(f"[Unit 5 · Step 1.1] 加载 {MODEL_ID} 分词器...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=os.environ["HF_TOKEN"])
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
if use_bf16:
    print(f"[Unit 5 · Step 1.2] L4/Ampere 检测通过 -> 纯 16-bit bfloat16 加载 {MODEL_ID}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        token=os.environ["HF_TOKEN"],
    )
else:
    print(f"[Unit 5 · Step 1.2] T4 回退模式 -> 4-bit nf4 加载 {MODEL_ID}...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        token=os.environ["HF_TOKEN"],
    )


def extract_gsm8k_gold(answer_field: str) -> str | None:
    m = re.search(r"####\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)", answer_field)
    if not m:
        return None
    return m.group(1).replace(",", "").strip()


def render_math_prompt(question: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


print("[Unit 5 · Step 1.3] 流式抽取 openai/gsm8k 算术题目 (仅取题干 + 最终数字答案，丢弃人工解题过程)...", flush=True)
train_stream = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
test_stream = load_dataset("openai/gsm8k", "main", split="test", streaming=True)

train_records = []
for row in train_stream:
    q = str(row["question"]).strip()
    gold = extract_gsm8k_gold(str(row["answer"]))
    if gold is not None and 40 <= len(q) <= 260:
        train_records.append(
            {
                "prompt": render_math_prompt(q),
                "question": q,
                "gold_answer": gold,
            }
        )
    if len(train_records) >= 240:
        break

eval_records = []
for row in test_stream:
    q = str(row["question"]).strip()
    gold = extract_gsm8k_gold(str(row["answer"]))
    if gold is not None and 40 <= len(q) <= 260:
        eval_records.append(
            {
                "prompt": render_math_prompt(q),
                "question": q,
                "gold_answer": gold,
            }
        )
    if len(eval_records) >= 20:
        break

train_dataset = Dataset.from_list(train_records)
eval_dataset = Dataset.from_list(eval_records)
print(
    f"✅ GSM8K RLVR 数据集就绪 (零人工推理范文) -> 训练集: {len(train_dataset)} 题 | 留出测试集: {len(eval_dataset)} 题 | "
    f"GPU 显存占用: {torch.cuda.memory_allocated() / 1e9:.2f} GB",
    flush=True,
)

model.eval()
for idx in range(2):
    sample = eval_dataset[idx]
    inputs = tokenizer(sample["prompt"], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=224,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
    print(
        f"\n--- [GRPO 前基线抽样 #{idx + 1} (生成 {len(gen_ids)}/224 tokens, Gold={sample['gold_answer']})] ---\n"
        f"Q: {sample['question']}\nA: {reply}\n",
        flush=True,
    )
