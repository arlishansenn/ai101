import os
import torch
from huggingface_hub import HfApi

print("\n================ 完整未截断 GRPO 强化学习轨迹 (log_history) ================", flush=True)
for entry in trainer.state.log_history:
    if "reward" not in entry:
        continue
    step = entry.get("step", 0)
    fmt_r = entry.get("rewards/strict_format_reward/mean", 0.0)
    math_r = entry.get("rewards/exact_math_reward/mean", 0.0)
    zero_std = entry.get("frac_reward_zero_std", 0.0)
    mean_len = entry.get("completions/mean_length", 0.0)
    clipped = entry.get("completions/clipped_ratio", 0.0)
    kl_val = entry.get("kl", 0.0)
    print(
        f"[Step {step:>2}] reward={entry['reward']:.3f} (fmt={fmt_r:.3f}, math={math_r:.3f}) | "
        f"zero_std={zero_std:.1%} | mean_len={mean_len:.1f} (clipped={clipped:.1%}) | kl={kl_val:.4f}",
        flush=True,
    )

trained_model = trainer.model
trained_model.eval()
trained_model.config.use_cache = True


def evaluate_policy(disable_lora: bool) -> dict:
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
        f_score = strict_format_reward([reply])[0]
        m_score = exact_math_reward([reply], [rec["gold_answer"]])[0]
        if f_score >= 0.5:
            strict_fmt_hits += 1
        if m_score >= 0.75:
            anchored_math_hits += 1
        details.append((i + 1, rec["question"], rec["gold_answer"], reply, gen_len, f_score, m_score))

    n = len(eval_dataset)
    return {
        "n": n,
        "strict_fmt_hits": strict_fmt_hits,
        "strict_fmt_rate": strict_fmt_hits / n,
        "math_hits": anchored_math_hits,
        "math_acc": anchored_math_hits / n,
        "avg_tokens": total_tokens / n,
        "truncated_rate": truncated_cnt / n,
        "details": details,
    }


print("\n[Unit 5 · Step 3.1] 评测留出测试集 GSM8K (20 题贪婪解码: GRPO 前 vs GRPO 后)...", flush=True)
base_res = evaluate_policy(disable_lora=True)
grpo_res = evaluate_policy(disable_lora=False)

n_eval = base_res["n"]
print(
    f"\n================ GSM8K 留出集 {n_eval} 题前后硬核对比 ================\n"
    f"GRPO 前底座 (关旁路 W0x)      -> 严格格式达标: {base_res['strict_fmt_hits']:>2}/{n_eval} ({base_res['strict_fmt_rate']:.1%}) | "
    f"<answer> 锚定算对: {base_res['math_hits']:>2}/{n_eval} ({base_res['math_acc']:.1%}) | "
    f"均长: {base_res['avg_tokens']:.1f} tok (超长截断 {base_res['truncated_rate']:.1%})\n"
    f"GRPO 后策略 (开旁路 W0x+BAx) -> 严格格式达标: {grpo_res['strict_fmt_hits']:>2}/{n_eval} ({grpo_res['strict_fmt_rate']:.1%}) | "
    f"<answer> 锚定算对: {grpo_res['math_hits']:>2}/{n_eval} ({grpo_res['math_acc']:.1%}) | "
    f"均长: {grpo_res['avg_tokens']:.1f} tok (超长截断 {grpo_res['truncated_rate']:.1%})",
    flush=True,
)

shown_indices = []
for b_item, g_item in zip(base_res["details"], grpo_res["details"]):
    if b_item[6] == 0.0 and g_item[6] >= 0.75:
        shown_indices.append(b_item[0] - 1)
    if len(shown_indices) >= 3:
        break
for idx in range(n_eval):
    if len(shown_indices) >= 3:
        break
    if idx not in shown_indices:
        shown_indices.append(idx)

for idx in shown_indices:
    b_it = base_res["details"][idx]
    g_it = grpo_res["details"][idx]
    print(f"\n{'=' * 14} GSM8K 推理对比 #{b_it[0]} (Gold={b_it[2]}) {'=' * 14}", flush=True)
    print(f"Question: {b_it[1]}", flush=True)
    print(f"\n[关旁路 W0x | {b_it[4]} tok | fmt={b_it[5]} | math={b_it[6]}]:\n{b_it[3]}", flush=True)
    print(f"\n[开旁路 GRPO | {g_it[4]} tok | fmt={g_it[5]} | math={g_it[6]}]:\n{g_it[3]}", flush=True)

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "huangdehua75/smollm3-3b-unit5-grpo-lora"
repo_url = api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
commit_info = api.upload_folder(
    folder_path="/content/unit5-smollm3-grpo-lora",
    repo_id=repo_id,
    repo_type="model",
    commit_message="Upload Unit 5 35-step GRPO RLVR LoRA adapter for SmolLM3-3B on GSM8K",
)
files = api.list_repo_files(repo_id=repo_id, repo_type="model")
print(f"\n☁️ HF_PRIVATE_UPLOAD_OK: {repo_url}", flush=True)
print(f"COMMIT_OID: {commit_info.oid}", flush=True)
print(f"REPO_FILES: {files}", flush=True)
