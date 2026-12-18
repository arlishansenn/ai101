import os
import re
import torch
from huggingface_hub import HfApi

print("\n================ 完整未截断 VLM SFT 训练与验证指标 (log_history) ================", flush=True)
for entry in trainer.state.log_history:
    step = entry.get("step", 0)
    if "eval_loss" in entry:
        acc_str = (
            f" | tok_acc={entry['eval_mean_token_accuracy']:.2%}"
            if "eval_mean_token_accuracy" in entry
            else ""
        )
        print(f"[Eval  Step {step:>3}] val_loss={entry['eval_loss']:.4f}{acc_str}", flush=True)
    elif "loss" in entry:
        acc_str = (
            f" | tok_acc={entry['mean_token_accuracy']:.2%}"
            if "mean_token_accuracy" in entry
            else ""
        )
        print(
            f"[Train Step {step:>3}] loss={entry['loss']:.4f}{acc_str} | "
            f"lr={entry.get('learning_rate', 0.0):.2e}",
            flush=True,
        )


def normalize_chartqa_answer(text: str) -> str:
    cleaned = text.strip().strip(".").strip()
    cleaned = re.sub(r"[%,$]", "", cleaned).strip().lower()
    return cleaned


def is_chartqa_match(pred: str, gold: str) -> tuple[bool, bool]:
    norm_p = normalize_chartqa_answer(pred)
    norm_g = normalize_chartqa_answer(gold)
    exact = norm_p == norm_g
    if exact:
        return True, True
    try:
        val_p = float(norm_p)
        val_g = float(norm_g)
        if val_g == 0:
            return False, abs(val_p) < 1e-4
        return False, abs(val_p - val_g) / abs(val_g) <= 0.05
    except ValueError:
        return False, False


trained_model = trainer.model
trained_model.eval()
trained_model.config.use_cache = True
vision_dtype = get_vision_dtype(trained_model)

n_eval = min(24, len(eval_dataset))
base_em, base_relaxed = 0, 0
lora_em, lora_relaxed = 0, 0
comparisons = []

for i in range(n_eval):
    rec = eval_dataset[i]
    idx = i + 1
    prompt_msgs = build_vlm_messages(rec["query"])
    rendered = processor.apply_chat_template(prompt_msgs, add_generation_prompt=True)
    inputs = processor(images=[rec["image"]], text=[rendered], return_tensors="pt").to(trained_model.device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=vision_dtype)
    in_len = inputs["input_ids"].shape[1]

    with torch.no_grad(), trained_model.disable_adapter():
        ref_out = trained_model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
        )
    ref_reply = processor.batch_decode(
        [ref_out[0][in_len:]], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    with torch.no_grad():
        ft_out = trained_model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
        )
    ft_reply = processor.batch_decode(
        [ft_out[0][in_len:]], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    b_em, b_rel = is_chartqa_match(ref_reply, rec["answer"])
    l_em, l_rel = is_chartqa_match(ft_reply, rec["answer"])
    base_em += int(b_em)
    base_relaxed += int(b_rel)
    lora_em += int(l_em)
    lora_relaxed += int(l_rel)
    comparisons.append((idx, rec["query"], rec["answer"], ref_reply, ft_reply, b_rel, l_rel))

print(
    f"\n================ ChartQA 验证集 {n_eval} 图对比汇总 ================\n"
    f"微调前底座 (关旁路 W0x)      -> Exact Match: {base_em}/{n_eval} ({base_em/n_eval:.1%}) | "
    f"Relaxed Acc (±5%): {base_relaxed}/{n_eval} ({base_relaxed/n_eval:.1%})\n"
    f"微调后 LoRA (开旁路 W0x+BAx) -> Exact Match: {lora_em}/{n_eval} ({lora_em/n_eval:.1%}) | "
    f"Relaxed Acc (±5%): {lora_relaxed}/{n_eval} ({lora_relaxed/n_eval:.1%})",
    flush=True,
)

shown = [c for c in comparisons if not c[5] and c[6]][:4]
if len(shown) < 4:
    for c in comparisons:
        if c not in shown:
            shown.append(c)
        if len(shown) >= 4:
            break

for idx, query, gold, ref_reply, ft_reply, b_ok, l_ok in shown:
    print(f"\n{'=' * 14} ChartQA 看图对比 #{idx} {'=' * 14}", flush=True)
    print(f"Question : {query}", flush=True)
    print(f"Gold     : {gold}", flush=True)
    print(f"[关旁路 W0x]      : {ref_reply!r} (match={b_ok})", flush=True)
    print(f"[开旁路 W0x+BAx]  : {ft_reply!r} (match={l_ok})", flush=True)

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "huangdehua75/smolvlm2-2.2b-unit3-vlm-lora"
repo_url = api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
commit_info = api.upload_folder(
    folder_path="/content/unit3-smolvlm2-chartqa-lora",
    repo_id=repo_id,
    repo_type="model",
    commit_message="Upload Unit 3 60-step LoRA VLM adapter for SmolVLM2-2.2B-Instruct on ChartQA",
)
files = api.list_repo_files(repo_id=repo_id, repo_type="model")
print(f"\n☁️ HF_PRIVATE_UPLOAD_OK: {repo_url}", flush=True)
print(f"COMMIT_OID: {commit_info.oid}", flush=True)
print(f"REPO_FILES: {files}", flush=True)
