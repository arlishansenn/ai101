import json
import os
import random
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
GOLDEN_PATH = Path("/content/unit6_golden_distill.jsonl")
assert GOLDEN_PATH.exists(), f"Missing uploaded golden dataset at {GOLDEN_PATH}"

STUDENT_SYSTEM_PROMPT = (
    "/system_override You are a concise math solver. "
    "First write brief step-by-step arithmetic inside <think>...</think> (at most 4 short lines, under 80 words). "
    "Then write ONLY the final number inside <answer>...</answer> with no units or extra text."
)

print(f"[Unit 6 · Phase 2.1] 加载 3B 学生底座 {MODEL_ID} 分词器与权重...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=os.environ["HF_TOKEN"])
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
if use_bf16:
    print(f"[Unit 6 · Phase 2.1] L4/Ampere 检测通过 -> 纯 16-bit bfloat16 加载 {MODEL_ID}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        token=os.environ["HF_TOKEN"],
    )
else:
    print(f"[Unit 6 · Phase 2.1] T4 回退模式 -> 4-bit nf4 加载 {MODEL_ID}...", flush=True)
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

print("[Unit 6 · Phase 2.2] 读取 GCP 教师合成的 Golden Dataset 并混入 ~20% 通用指令 Replay Buffer (Data Mixing 防遗忘)...", flush=True)
synth_rows = []
for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    synth_rows.append(
        {
            "prompt": rec["prompt"],
            "completion": rec["completion"],
            "mixture_source": "synthetic_math_teacher",
        }
    )

# Mix ~20% general instruction Replay Buffer (1/4 of synthetic count => 20% of total mix)
target_replay = max(20, round(len(synth_rows) * 0.25))
replay_rows = []
smoltalk_stream = load_dataset(
    "HuggingFaceTB/smoltalk",
    "everyday-conversations",
    split="train",
    streaming=True,
)
for row in smoltalk_stream:
    msgs = row.get("messages") or []
    # Pick a clean single-turn or second-turn substantive user->assistant exchange
    chosen_pair = None
    for i in range(len(msgs) - 1):
        if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
            u = str(msgs[i].get("content", "")).strip()
            a = str(msgs[i + 1].get("content", "")).strip()
            if 25 <= len(u) <= 300 and 40 <= len(a) <= 600:
                chosen_pair = (u, a)
                break
    if chosen_pair is None:
        continue
    u_txt, a_txt = chosen_pair
    replay_rows.append(
        {
            "prompt": [
                {"role": "system", "content": "/no_think"},
                {"role": "user", "content": u_txt},
            ],
            "completion": [
                {"role": "assistant", "content": a_txt},
            ],
            "mixture_source": "general_replay_buffer",
        }
    )
    if len(replay_rows) >= target_replay:
        break

mixed_rows = synth_rows + replay_rows
rng = random.Random(42)
rng.shuffle(mixed_rows)

train_dataset = Dataset.from_list(
    [{"prompt": r["prompt"], "completion": r["completion"]} for r in mixed_rows]
)
mix_summary = {
    "synthetic_math_count": len(synth_rows),
    "general_replay_count": len(replay_rows),
    "total_train_count": len(mixed_rows),
    "replay_ratio": round(len(replay_rows) / max(len(mixed_rows), 1), 4),
}


def extract_gsm8k_gold(answer_field: str) -> str | None:
    m = re.search(r"####\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)", answer_field)
    if not m:
        return None
    return m.group(1).replace(",", "").strip()


def render_math_prompt(question: str) -> str:
    msgs = [
        {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# Exact same 20 held-out GSM8K test questions as Unit 5 for apples-to-apples comparison
test_stream = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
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

eval_dataset = Dataset.from_list(eval_records)

print(
    f"✅ 混合蒸馏训练集就绪 -> 教师合成数学: {mix_summary['synthetic_math_count']} 条 + "
    f"通用指令 Replay Buffer: {mix_summary['general_replay_count']} 条 "
    f"(Replay 占比 {mix_summary['replay_ratio']:.1%}, 总计 {mix_summary['total_train_count']} 条) | "
    f"留出测试集: {len(eval_dataset)} 题 (与 Unit 5 同题同尺) | "
    f"GPU 显存占用: {torch.cuda.memory_allocated() / 1e9:.2f} GB",
    flush=True,
)
print(
    f"[抽检第 1 条合成范文]\nQ: {synth_rows[0]['prompt'][1]['content']}\nA: {synth_rows[0]['completion'][0]['content']}\n",
    flush=True,
)
