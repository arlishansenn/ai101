import inspect
import os
import time

os.environ["COLUMNS"] = "240"

import torch
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer


class CleanMetricsCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step
        if "eval_loss" in logs:
            acc_str = (
                f" | tok_acc={logs['eval_mean_token_accuracy']:.2%}"
                if "eval_mean_token_accuracy" in logs
                else ""
            )
            print(f"\n[Eval  Step {step:>3}] val_loss={logs['eval_loss']:.4f}{acc_str}", flush=True)
        elif "loss" in logs:
            acc_str = (
                f" | tok_acc={logs['mean_token_accuracy']:.2%}"
                if "mean_token_accuracy" in logs
                else ""
            )
            print(
                f"\n[Train Step {step:>3}] loss={logs['loss']:.4f}{acc_str} | "
                f"lr={logs.get('learning_rate', 0.0):.2e}",
                flush=True,
            )


def get_vision_dtype(m: torch.nn.Module) -> torch.dtype:
    base = m.get_base_model() if hasattr(m, "get_base_model") else m
    vision_mod = getattr(getattr(base, "model", base), "vision_model", base)
    return next(vision_mod.parameters()).dtype


if isinstance(model, PeftModel):
    model = model.unload()

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
model.config.use_cache = False

if getattr(model, "is_loaded_in_4bit", False):
    model = prepare_model_for_kbit_training(model)
    if not use_bf16:
        model.config.torch_dtype = torch.float16
        for p in model.parameters():
            if p.dtype == torch.bfloat16:
                p.data = p.data.to(torch.float32)
        for b in model.buffers():
            if b.dtype == torch.bfloat16:
                b.data = b.data.to(torch.float32)
elif hasattr(model, "enable_input_require_grads"):
    model.enable_input_require_grads()

image_token_id = model.config.image_token_id
eos_token_id = processor.tokenizer.eos_token_id
assistant_header_ids = processor.tokenizer.encode("\nAssistant:", add_special_tokens=False)


def vlm_collate_fn(examples: list[dict]) -> dict[str, torch.Tensor]:
    texts = [
        processor.apply_chat_template(
            build_vlm_messages(ex["query"], ex["answer"]),
            add_generation_prompt=False,
        )
        for ex in examples
    ]
    images = [[ex["image"]] for ex in examples]
    batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    if "pixel_values" in batch:
        batch["pixel_values"] = batch["pixel_values"].to(dtype=get_vision_dtype(model))

    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    labels[labels == image_token_id] = -100

    for idx, seq in enumerate(batch["input_ids"]):
        eos_positions = (seq == eos_token_id).nonzero(as_tuple=True)[0]
        if len(eos_positions) >= 2:
            user_eos = int(eos_positions[-2].item())
            last_eos = int(eos_positions[-1].item())
            header_end = user_eos + 1 + len(assistant_header_ids)
            if seq[user_eos + 1 : header_end].tolist() == assistant_header_ids:
                ans_start = header_end
            else:
                ans_start = user_eos + 1
                for pos in range(user_eos + 1, min(user_eos + 8, last_eos)):
                    if ":" in processor.tokenizer.decode([int(seq[pos].item())]):
                        ans_start = pos + 1
                        break
            labels[idx, :ans_start] = -100
            labels[idx, last_eos + 1 :] = -100

    batch["labels"] = labels
    return batch


probe_batch = vlm_collate_fn([train_dataset[0]])
probe_labels = probe_batch["labels"][0]
valid_label_ids = probe_labels[probe_labels != -100].tolist()
masked_count = int((probe_labels == -100).sum().item())
print(
    f"[掩码核验] 单样本总长={len(probe_labels)} tokens | "
    f"labels=-100 掩码数={masked_count} (含全部 <image> 与提问) | "
    f"唯一算 Loss 的目标 token={valid_label_ids} -> {processor.tokenizer.decode(valid_label_ids)!r}",
    flush=True,
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

sig_params = inspect.signature(SFTConfig).parameters
extra_kw = {}
if "max_length" in sig_params:
    extra_kw["max_length"] = None
elif "max_seq_length" in sig_params:
    extra_kw["max_seq_length"] = None
if "dataset_kwargs" in sig_params:
    extra_kw["dataset_kwargs"] = {"skip_prepare_dataset": True}

sft_config = SFTConfig(
    output_dir="/content/smolvlm2-chartqa-checkpoints",
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_steps=6,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    max_steps=60,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="adamw_torch_fused",
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=20,
    save_strategy="no",
    remove_unused_columns=False,
    bf16=use_bf16,
    fp16=False,
    report_to="none",
    **extra_kw,
)

trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=peft_config,
    data_collator=vlm_collate_fn,
    processing_class=processor,
    callbacks=[CleanMetricsCallback()],
)

if not use_bf16:
    for p in trainer.model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)

trainer.model.print_trainable_parameters()

print("📊 计算微调前 Step 0 初始验证集 Loss...", flush=True)
init_eval = trainer.evaluate()
print(f"[Eval  Step   0] init_val_loss={init_eval['eval_loss']:.4f}", flush=True)

t0 = time.time()
print(f"🚀 启动 60 步 SmolVLM2 多模态 LoRA SFT (pure_bf16={use_bf16}, r=16, lr=1e-4)...", flush=True)
train_result = trainer.train()
final_eval = trainer.evaluate()
print(f"📊 最终验证集指标: init_val_loss={init_eval['eval_loss']:.4f} -> final_val_loss={final_eval['eval_loss']:.4f}", flush=True)

save_dir = "/content/unit3-smolvlm2-chartqa-lora"
trainer.save_model(save_dir)
processor.save_pretrained(save_dir)
print(f"✅ SmolVLM2 多模态 LoRA 微调完成并存盘至 {save_dir}！耗时: {(time.time() - t0)/60:.1f} 分钟", flush=True)
