import json
import os
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi

STRICT_FULL_RE = re.compile(
    r"^\s*<think>\s*(.+?)\s*</think>\s*<answer>\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*</answer>\s*$",
    re.DOTALL,
)
ANSWER_SLOT_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
SINGLE_NUMBER_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


def strict_format_score(text: str) -> float:
    if (
        text.count("<think>") > 1
        or text.count("</think>") > 1
        or text.count("<answer>") > 1
        or text.count("</answer>") > 1
    ):
        return 0.0
    m = STRICT_FULL_RE.match(text)
    if m and len(m.group(1).strip()) >= 8:
        return 0.5
    return 0.0


def exact_math_score(text: str, gold_str: str) -> float:
    if (
        text.count("<answer>") != 1
        or text.count("</answer>") != 1
        or text.count("<think>") > 1
        or text.count("</think>") > 1
    ):
        return 0.0
    m = ANSWER_SLOT_RE.search(text)
    if not m:
        return 0.0
    slot_body = m.group(1).strip()
    nums = SINGLE_NUMBER_RE.findall(slot_body)
    if len(nums) != 1:
        return 0.0
    try:
        pred_val = float(nums[0].replace(",", ""))
        gold_val = float(str(gold_str).replace(",", ""))
    except ValueError:
        return 0.0
    if abs(pred_val - gold_val) > 1e-4:
        return 0.0
    return 1.0 if slot_body == nums[0] else 0.75


print("\n================ 完整蒸馏 SFT 训练轨迹 (log_history) ================", flush=True)
train_trajectory = []
for entry in trainer.state.log_history:
    if "loss" not in entry:
        continue
    row = {
        "step": entry.get("step", 0),
        "loss": round(float(entry["loss"]), 4),
        "mean_token_accuracy": round(float(entry["mean_token_accuracy"]), 4)
        if "mean_token_accuracy" in entry
        else None,
        "learning_rate": entry.get("learning_rate"),
    }
    train_trajectory.append(row)
    acc_str = f" | mean_tok_acc={row['mean_token_accuracy']:.1%}" if row["mean_token_accuracy"] is not None else ""
    print(f"[Step {row['step']:>2}] loss={row['loss']:.4f}{acc_str}", flush=True)

trained_model = trainer.model
trained_model.eval()
trained_model.config.use_cache = True
tokenizer.padding_side = "left"


def evaluate_gsm8k(disable_lora: bool) -> dict:
    strict_fmt_hits = 0
    anchored_math_hits = 0
    truncated_cnt = 0
    total_tokens = 0
    details = []

    for i in range(len(eval_dataset)):
        rec = eval_dataset[i]
        inputs = tokenizer(rec["prompt"], return_tensors="pt").to(trained_model.device)
        in_len = inputs["input_ids"].shape[1]

        if disable_lora:
            with torch.no_grad(), trained_model.disable_adapter():
                out = trained_model.generate(
                    **inputs,
                    max_new_tokens=224,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
        else:
            with torch.no_grad():
                out = trained_model.generate(
                    **inputs,
                    max_new_tokens=224,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

        gen_ids = out[0][in_len:]
        gen_len = int(len(gen_ids))
        total_tokens += gen_len
        if gen_len >= 224:
            truncated_cnt += 1

        reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        f_score = strict_format_score(reply)
        m_score = exact_math_score(reply, rec["gold_answer"])
        if f_score >= 0.5:
            strict_fmt_hits += 1
        if m_score >= 0.75:
            anchored_math_hits += 1
        details.append(
            {
                "index": i + 1,
                "question": rec["question"],
                "gold_answer": rec["gold_answer"],
                "reply": reply,
                "tokens": gen_len,
                "fmt_score": f_score,
                "math_score": m_score,
            }
        )

    n = len(eval_dataset)
    return {
        "n": n,
        "strict_fmt_hits": strict_fmt_hits,
        "strict_fmt_rate": round(strict_fmt_hits / n, 4),
        "math_hits": anchored_math_hits,
        "math_acc": round(anchored_math_hits / n, 4),
        "avg_tokens": round(total_tokens / n, 1),
        "truncated_rate": round(truncated_cnt / n, 4),
        "details": details,
    }


print("\n[Unit 6 · Phase 2.4] 评测留出测试集 GSM8K (20 题贪婪解码，与 Unit 5 100% 同题同尺: 蒸馏前 vs 蒸馏后)...", flush=True)
t_gsm = time.time()
base_gsm = evaluate_gsm8k(disable_lora=True)
distill_gsm = evaluate_gsm8k(disable_lora=False)
gsm_elapsed = time.time() - t_gsm

n_eval = base_gsm["n"]
print(
    f"\n================ GSM8K 留出集 {n_eval} 题前后对比 (耗时 {gsm_elapsed:.1f}s) ================\n"
    f"蒸馏前原底座 (关旁路 W0x)        -> 严格格式达标: {base_gsm['strict_fmt_hits']:>2}/{n_eval} ({base_gsm['strict_fmt_rate']:.1%}) | "
    f"<answer> 锚定算对: {base_gsm['math_hits']:>2}/{n_eval} ({base_gsm['math_acc']:.1%}) | "
    f"均长: {base_gsm['avg_tokens']:.1f} tok (截断 {base_gsm['truncated_rate']:.1%})\n"
    f"35B->3B 蒸馏后 (开旁路 W0x+BAx)  -> 严格格式达标: {distill_gsm['strict_fmt_hits']:>2}/{n_eval} ({distill_gsm['strict_fmt_rate']:.1%}) | "
    f"<answer> 锚定算对: {distill_gsm['math_hits']:>2}/{n_eval} ({distill_gsm['math_acc']:.1%}) | "
    f"均长: {distill_gsm['avg_tokens']:.1f} tok (截断 {distill_gsm['truncated_rate']:.1%})",
    flush=True,
)


def score_arc_choice_logprobs(prompt_text: str, labels: list[str], disable_lora: bool) -> str:
    inputs = tokenizer(prompt_text, return_tensors="pt").to(trained_model.device)
    if disable_lora:
        with torch.no_grad(), trained_model.disable_adapter():
            logits = trained_model(**inputs).logits[0, -1, :]
    else:
        with torch.no_grad():
            logits = trained_model(**inputs).logits[0, -1, :]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    scores = {}
    for lbl in labels:
        cand_ids = tokenizer.encode(f" {lbl}", add_special_tokens=False)
        if not cand_ids:
            cand_ids = tokenizer.encode(lbl, add_special_tokens=False)
        scores[lbl] = float(log_probs[cand_ids[0]].item())
    return max(scores, key=scores.get)


print("\n[Unit 6 · Phase 2.5] 运行 ARC-Challenge (test 50 题单次前向 Log-Likelihood) 核验 Replay Buffer 防遗忘效果...", flush=True)
t_arc = time.time()
arc_stream = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", streaming=True)
arc_total = 0
base_arc_ok = 0
distill_arc_ok = 0

for row in arc_stream:
    labels = list(row["choices"]["label"])
    texts = list(row["choices"]["text"])
    gold = str(row["answerKey"]).strip()
    if gold not in labels or len(labels) < 3:
        continue
    options_block = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
    prompt_text = f"Question: {row['question'].strip()}\n{options_block}\nAnswer:"
    base_arc_ok += int(score_arc_choice_logprobs(prompt_text, labels, disable_lora=True) == gold)
    distill_arc_ok += int(score_arc_choice_logprobs(prompt_text, labels, disable_lora=False) == gold)
    arc_total += 1
    if arc_total >= 50:
        break

arc_elapsed = time.time() - t_arc
arc_delta_pp = round((distill_arc_ok - base_arc_ok) / arc_total * 100.0, 2)
print(
    f"ARC-Challenge 50 题防遗忘检验 ({arc_elapsed:.1f}s): "
    f"原底座 {base_arc_ok}/{arc_total} ({base_arc_ok / arc_total:.1%}) -> "
    f"蒸馏后 {distill_arc_ok}/{arc_total} ({distill_arc_ok / arc_total:.1%}) | "
    f"Delta = {arc_delta_pp:+.2f} pp (门禁红线 >= -2.00 pp)",
    flush=True,
)

shown_indices = []
for b_item, d_item in zip(base_gsm["details"], distill_gsm["details"]):
    if b_item["math_score"] == 0.0 and d_item["math_score"] >= 0.75:
        shown_indices.append(b_item["index"] - 1)
    if len(shown_indices) >= 3:
        break
for idx in range(n_eval):
    if len(shown_indices) >= 3:
        break
    if idx not in shown_indices:
        shown_indices.append(idx)

sample_comparisons = []
for idx in shown_indices:
    b_it = base_gsm["details"][idx]
    d_it = distill_gsm["details"][idx]
    sample_comparisons.append({"base": b_it, "distilled": d_it})
    print(f"\n{'=' * 14} GSM8K 蒸馏推理对比 #{b_it['index']} (Gold={b_it['gold_answer']}) {'=' * 14}", flush=True)
    print(f"Question: {b_it['question']}", flush=True)
    print(f"\n[蒸馏前原底座 | {b_it['tokens']} tok | fmt={b_it['fmt_score']} | math={b_it['math_score']}]:\n{b_it['reply']}", flush=True)
    print(f"\n[35B->3B 蒸馏后 | {d_it['tokens']} tok | fmt={d_it['fmt_score']} | math={d_it['math_score']}]:\n{d_it['reply']}", flush=True)

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "huangdehua75/smollm3-3b-unit6-distill-lora"
repo_url = api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
commit_info = api.upload_folder(
    folder_path="/content/unit6-smollm3-distill-lora",
    repo_id=repo_id,
    repo_type="model",
    commit_message="Upload Unit 6 Qwen4-35B->SmolLM3-3B black-box distillation LoRA adapter with 20% replay buffer",
)
files = api.list_repo_files(repo_id=repo_id, repo_type="model")
print(f"\n☁️ HF_PRIVATE_UPLOAD_OK: {repo_url}", flush=True)
print(f"COMMIT_OID: {commit_info.oid}", flush=True)
print(f"REPO_FILES: {files}", flush=True)

report = {
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "student_base_model": MODEL_ID,
    "hf_private_repo": repo_id,
    "hf_commit_oid": commit_info.oid,
    "data_mixing": mix_summary,
    "train_elapsed_sec": round(train_elapsed_sec, 2),
    "train_trajectory": train_trajectory,
    "gsm8k_heldout_20": {
        "base": {k: v for k, v in base_gsm.items() if k != "details"},
        "distilled": {k: v for k, v in distill_gsm.items() if k != "details"},
        "elapsed_sec": round(gsm_elapsed, 2),
    },
    "arc_challenge_50_antiforgetting": {
        "num_questions": arc_total,
        "base_correct": base_arc_ok,
        "distilled_correct": distill_arc_ok,
        "base_acc": round(base_arc_ok / arc_total, 4),
        "distilled_acc": round(distill_arc_ok / arc_total, 4),
        "delta_pp": arc_delta_pp,
        "pass_gate": arc_delta_pp >= -2.0,
        "elapsed_sec": round(arc_elapsed, 2),
    },
    "sample_comparisons": sample_comparisons,
}
Path("/content/unit6_eval_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("✅ 评测汇总已写入 /content/unit6_eval_report.json", flush=True)
