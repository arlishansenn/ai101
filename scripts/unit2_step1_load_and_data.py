import os
from itertools import islice
from pathlib import Path
import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

token_file = Path("/content/.hf_token")
if token_file.exists():
    os.environ["HF_TOKEN"] = token_file.read_text().strip()
    token_file.unlink()

assert os.environ.get("HF_TOKEN", "").startswith("hf_"), "Missing HF_TOKEN in kernel environment"

model_id = "HuggingFaceTB/SmolLM3-3B"
print(f"[Unit 2 · Step 1.1] 加载 {model_id} 分词器...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

use_bf16 = torch.cuda.is_bf16_supported()
if use_bf16:
    print(f"[Unit 2 · Step 1.2] L4/Ampere 检测通过 -> 纯 16-bit bfloat16 加载 {model_id} 底座...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
else:
    print(f"[Unit 2 · Step 1.2] T4 回退模式 -> 4-bit nf4 加载 {model_id} 底座...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

eval_prompts = [
    "Give one direct, practical tip to fall asleep faster tonight without any introductory fluff.",
    "Explain why the sky appears blue during the day in three concise bullet points.",
]

model.eval()
baseline_outputs = {}
for idx, text in enumerate(eval_prompts, 1):
    msgs = [{"role": "user", "content": text}]
    rendered = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    baseline_outputs[text] = reply
    print(f"\n--- [DPO 前 SFT 基准回答 #{idx}] ---\nQ: {text}\nA: {reply}\n", flush=True)

print("[Unit 2 · Step 1.3] 流式抽取 1,000 对 ultrafeedback_binarized 偏好样本...", flush=True)
stream_ds = load_dataset("trl-lib/ultrafeedback_binarized", split="train", streaming=True)

records = []
for row in stream_ds:
    chosen_msgs = row["chosen"]
    rejected_msgs = row["rejected"]
    if (
        len(chosen_msgs) >= 2
        and len(rejected_msgs) >= 2
        and chosen_msgs[:-1] == rejected_msgs[:-1]
        and chosen_msgs[-2]["role"] == "user"
        and chosen_msgs[-1]["role"] == "assistant"
        and rejected_msgs[-1]["role"] == "assistant"
    ):
        records.append(
            {
                "prompt": [{"role": "system", "content": "/no_think"}, *chosen_msgs[:-1]],
                "chosen": [chosen_msgs[-1]],
                "rejected": [rejected_msgs[-1]],
            }
        )
    if len(records) >= 1000:
        break

full_ds = Dataset.from_list(records)
split_ds = full_ds.train_test_split(test_size=100, seed=42)
train_dataset, eval_dataset = split_ds["train"], split_ds["test"]
print(f"✅ 偏好数据准备完毕 -> 训练集: {len(train_dataset)} 对 | 验证集: {len(eval_dataset)} 对", flush=True)
