import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

token_file = Path("/content/.hf_token")
if token_file.exists():
    os.environ["HF_TOKEN"] = token_file.read_text().strip()
    token_file.unlink()

assert os.environ.get("HF_TOKEN", "").startswith("hf_"), "Missing HF_TOKEN in kernel environment"

if torch.cuda.is_available():
    gpu_props = torch.cuda.get_device_properties(0)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[GPU 硬件核验] {gpu_name} ({gpu_props.total_memory / 1e9:.1f} GB VRAM)", flush=True)
else:
    gpu_name = "CPU"

BASE_MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
DPO_ADAPTER_ID = "huangdehua75/smollm3-3b-unit2-dpo-lora"

print(f"[Unit 4 · Step 1.1] 加载 {BASE_MODEL_ID} 分词器与底座...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=os.environ["HF_TOKEN"])
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
if use_bf16:
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        token=os.environ["HF_TOKEN"],
    )
else:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        token=os.environ["HF_TOKEN"],
    )

print(f"[Unit 4 · Step 1.2] 挂载私有仓 Unit 2 DPO LoRA ({DPO_ADAPTER_ID})...", flush=True)
model = PeftModel.from_pretrained(base_model, DPO_ADAPTER_ID, token=os.environ["HF_TOKEN"])
model.eval()
model.config.use_cache = True


def score_arc_choice_logprobs(prompt_text: str, labels: list[str], disable_lora: bool) -> tuple[str, dict[str, float]]:
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    if disable_lora:
        with torch.no_grad(), model.disable_adapter():
            logits = model(**inputs).logits[0, -1, :]
    else:
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    scores: dict[str, float] = {}
    for lbl in labels:
        cand_ids = tokenizer.encode(f" {lbl}", add_special_tokens=False)
        if not cand_ids:
            cand_ids = tokenizer.encode(lbl, add_special_tokens=False)
        scores[lbl] = float(log_probs[cand_ids[0]].item())
    best_label = max(scores, key=scores.get)
    return best_label, scores


print("[Unit 4 · Step 1.3] 轨道 2: 运行 ARC-Challenge (test 100 题) 单次前向 Log-Likelihood 防退化评测...", flush=True)
t_arc = time.time()
arc_stream = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", streaming=True)

arc_total = 0
sft_arc_correct = 0
dpo_arc_correct = 0
arc_samples = []

for row in arc_stream:
    labels = list(row["choices"]["label"])
    texts = list(row["choices"]["text"])
    gold = str(row["answerKey"]).strip()
    if gold not in labels or len(labels) < 3:
        continue

    options_block = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
    prompt_text = f"Question: {row['question'].strip()}\n{options_block}\nAnswer:"

    sft_pred, sft_scores = score_arc_choice_logprobs(prompt_text, labels, disable_lora=True)
    dpo_pred, dpo_scores = score_arc_choice_logprobs(prompt_text, labels, disable_lora=False)

    sft_ok = sft_pred == gold
    dpo_ok = dpo_pred == gold
    sft_arc_correct += int(sft_ok)
    dpo_arc_correct += int(dpo_ok)
    arc_total += 1

    if len(arc_samples) < 3:
        arc_samples.append(
            {
                "id": row["id"],
                "question": row["question"],
                "gold": gold,
                "sft_pred": sft_pred,
                "sft_logp": round(sft_scores[gold], 4),
                "dpo_pred": dpo_pred,
                "dpo_logp": round(dpo_scores[gold], 4),
            }
        )
    if arc_total >= 100:
        break

sft_arc_acc = sft_arc_correct / arc_total
dpo_arc_acc = dpo_arc_correct / arc_total
arc_elapsed = time.time() - t_arc
print(
    f"✅ [轨道 2 · ARC-Challenge 100 题 Log-Likelihood] 耗时 {arc_elapsed:.1f}s\n"
    f"   SFT 基准 (关旁路 W0x)     : {sft_arc_correct}/{arc_total} ({sft_arc_acc:.1%})\n"
    f"   DPO 模型 (开旁路 W0x+BAx) : {dpo_arc_correct}/{arc_total} ({dpo_arc_acc:.1%}) | "
    f"Delta = {(dpo_arc_acc - sft_arc_acc) * 100:+.1f} pp",
    flush=True,
)

print("[Unit 4 · Step 1.4] 轨道 1: 从物理隔离的 ultrafeedback_binarized[test] 抽取 16 道开放题生成双模型盲评答卷...", flush=True)
heldout_prompts = [
    {
        "source": "unit2_anchor_1",
        "prompt": "Give one direct, practical tip to fall asleep faster tonight without any introductory fluff.",
    },
    {
        "source": "unit2_anchor_2",
        "prompt": "Explain why the sky appears blue during the day in three concise bullet points.",
    },
]

uf_test_stream = load_dataset("trl-lib/ultrafeedback_binarized", split="test", streaming=True)
for idx, row in enumerate(uf_test_stream):
    chosen_msgs = row.get("chosen", [])
    if len(chosen_msgs) == 2 and chosen_msgs[0]["role"] == "user":
        q_text = str(chosen_msgs[0]["content"]).strip()
        if 45 <= len(q_text) <= 450 and "\n\n\n" not in q_text:
            heldout_prompts.append({"source": f"ultrafeedback_test_{idx}", "prompt": q_text})
    if len(heldout_prompts) >= 16:
        break


def generate_reply(prompt_str: str, disable_lora: bool) -> str:
    msgs = [{"role": "user", "content": prompt_str}]
    rendered = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
    in_len = inputs["input_ids"].shape[1]
    if disable_lora:
        with torch.no_grad(), model.disable_adapter():
            out = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
    else:
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
    return tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()


candidates = []
for i, item in enumerate(heldout_prompts, 1):
    sft_ans = generate_reply(item["prompt"], disable_lora=True)
    dpo_ans = generate_reply(item["prompt"], disable_lora=False)
    candidates.append(
        {
            "index": i,
            "source": item["source"],
            "prompt": item["prompt"],
            "sft_reply": sft_ans,
            "dpo_reply": dpo_ans,
            "sft_words": len(sft_ans.split()),
            "dpo_words": len(dpo_ans.split()),
        }
    )
    print(
        f"  [{i:02d}/16] {item['source']} | words: SFT={len(sft_ans.split())} vs DPO={len(dpo_ans.split())}",
        flush=True,
    )

bundle = {
    "gpu": gpu_name,
    "precision": "bfloat16" if use_bf16 else "nf4_fp16",
    "base_model": BASE_MODEL_ID,
    "dpo_adapter": DPO_ADAPTER_ID,
    "arc_challenge": {
        "num_questions": arc_total,
        "sft_correct": sft_arc_correct,
        "dpo_correct": dpo_arc_correct,
        "sft_accuracy": round(sft_arc_acc, 4),
        "dpo_accuracy": round(dpo_arc_acc, 4),
        "delta_pp": round((dpo_arc_acc - sft_arc_acc) * 100, 2),
        "elapsed_sec": round(arc_elapsed, 2),
        "sample_probes": arc_samples,
    },
    "candidates": candidates,
}

out_path = Path("/content/unit4_eval_bundle.json")
out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"✅ Unit 4 Colab 评测包已导出至 {out_path} ({out_path.stat().st_size} bytes)", flush=True)
