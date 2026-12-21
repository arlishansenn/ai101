import inspect
import os
import time

os.environ["COLUMNS"] = "240"

import torch
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer


class CleanDistillMetricsCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        step = state.global_step
        loss_val = logs.get("loss", 0.0)
        tok_acc = logs.get("mean_token_accuracy")
        lr_val = logs.get("learning_rate", 0.0)
        acc_str = f" | mean_tok_acc={tok_acc:.1%}" if tok_acc is not None else ""
        print(
            f"[Distill SFT Step {step:>2}/{state.max_steps}] loss={loss_val:.4f}{acc_str} | lr={lr_val:.2e}",
            flush=True,
        )


if isinstance(model, PeftModel):
    model = model.unload()

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
if getattr(model, "is_loaded_in_4bit", False):
    model = prepare_model_for_kbit_training(model)
    if not use_bf16:
        model.config.torch_dtype = torch.float16
        for p in model.parameters():
            if p.dtype == torch.bfloat16:
                p.data = p.data.to(torch.float32)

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
    extra_kw["max_length"] = 512
elif "max_seq_length" in sig_params:
    extra_kw["max_seq_length"] = 512
if "completion_only_loss" in sig_params:
    extra_kw["completion_only_loss"] = True
if "packing" in sig_params:
    extra_kw["packing"] = False
if "warmup_ratio" in sig_params:
    extra_kw["warmup_ratio"] = 0.1
elif "warmup_steps" in sig_params:
    extra_kw["warmup_steps"] = 5

sft_config = SFTConfig(
    output_dir="/content/smollm3-unit6-distill-checkpoints",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=1.5e-4,
    lr_scheduler_type="cosine",
    gradient_checkpointing=True,
    optim="adamw_torch_fused",
    logging_steps=5,
    save_strategy="no",
    bf16=use_bf16,
    fp16=False,
    report_to="none",
    **extra_kw,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=sft_config,
    callbacks=[CleanDistillMetricsCallback()],
)

if not use_bf16:
    for p in trainer.model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)

trainer.model.print_trainable_parameters()

t0 = time.time()
print(
    f"🚀 启动 Unit 6 黑盒序列级知识蒸馏 SFT (completion_only_loss=True, 3 epochs, eff_bs=8, lr=1.5e-4, bf16={use_bf16})...",
    flush=True,
)
trainer.train()

save_dir = "/content/unit6-smollm3-distill-lora"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
train_elapsed_sec = time.time() - t0
print(f"✅ 混合蒸馏 SFT 完成并存盘至 {save_dir}！耗时: {train_elapsed_sec / 60:.2f} 分钟", flush=True)
