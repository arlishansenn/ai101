import os
import torch
from huggingface_hub import HfApi

print("\n================ 完整未截断 DPO 训练与验证指标 (log_history) ================", flush=True)
for entry in trainer.state.log_history:
    step = entry.get("step")
    if "eval_loss" in entry:
        print(
            f"[Eval  Step {step:>3}] val_loss={entry['eval_loss']:.4f} | "
            f"reward_acc={entry.get('eval_rewards/accuracies', 0.0):.2%} | "
            f"margin={entry.get('eval_rewards/margins', 0.0):+.4f} | "
            f"rew_w={entry.get('eval_rewards/chosen', 0.0):+.4f} | "
            f"rew_l={entry.get('eval_rewards/rejected', 0.0):+.4f}",
            flush=True,
        )
    elif "loss" in entry:
        print(
            f"[Train Step {step:>3}] loss={entry['loss']:.4f} | "
            f"reward_acc={entry.get('rewards/accuracies', 0.0):.2%} | "
            f"margin={entry.get('rewards/margins', 0.0):+.4f} | "
            f"rew_w={entry.get('rewards/chosen', 0.0):+.4f} | "
            f"rew_l={entry.get('rewards/rejected', 0.0):+.4f} | "
            f"lr={entry.get('learning_rate', 0.0):.2e}",
            flush=True,
        )

trained_model = trainer.model
trained_model.eval()
trained_model.config.use_cache = True

for idx, text in enumerate(eval_prompts, 1):
    msgs = [{"role": "user", "content": text}]
    rendered = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(rendered, return_tensors="pt").to(trained_model.device)

    with torch.no_grad(), trained_model.disable_adapter():
        ref_out = trained_model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    ref_reply = tokenizer.decode(ref_out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    with torch.no_grad():
        dpo_out = trained_model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    dpo_reply = tokenizer.decode(dpo_out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    print(f"\n{'=' * 16} 对比测试 #{idx} {'=' * 16}", flush=True)
    print(f"Prompt: {text}", flush=True)
    print(f"\n[关旁路 π_ref (纯 W0x)]:\n{ref_reply}", flush=True)
    print(f"\n[开旁路 π_θ (W0x + BAx, DPO 对齐后)]:\n{dpo_reply}", flush=True)

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "huangdehua75/smollm3-3b-unit2-dpo-lora"
repo_url = api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
commit_info = api.upload_folder(
    folder_path="/content/unit2-smollm3-dpo-lora",
    repo_id=repo_id,
    repo_type="model",
    commit_message="Upload Unit 2 80-step bf16 LoRA DPO adapter for SmolLM3-3B",
)
files = api.list_repo_files(repo_id=repo_id, repo_type="model")
print(f"\n☁️ HF_PRIVATE_UPLOAD_OK: {repo_url}", flush=True)
print(f"COMMIT_OID: {commit_info.oid}", flush=True)
print(f"REPO_FILES: {files}", flush=True)
