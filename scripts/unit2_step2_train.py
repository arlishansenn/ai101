import inspect
import os
import time

os.environ["COLUMNS"] = "240"

import torch
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import TrainerCallback
from trl import DPOConfig, DPOTrainer


class CleanMetricsCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step
        if "eval_loss" in logs:
            print(
                f"\n[Eval  Step {step:>3}] val_loss={logs['eval_loss']:.4f} | "
                f"acc={logs.get('eval_rewards/accuracies', 0.0):.2%} | "
                f"margin={logs.get('eval_rewards/margins', 0.0):+.4f}",
                flush=True,
            )
        elif "loss" in logs:
            print(
                f"\n[Train Step {step:>3}] loss={logs['loss']:.4f} | "
                f"acc={logs.get('rewards/accuracies', 0.0):.2%} | "
                f"margin={logs.get('rewards/margins', 0.0):+.4f}",
                flush=True,
            )

if isinstance(model, PeftModel):
    model = model.unload()

use_bf16 = torch.cuda.is_bf16_supported()
model.config.use_cache = False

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
    target_modules="all-linear",
)

sig_params = inspect.signature(DPOConfig).parameters
extra_kw = {}
if "max_length" in sig_params:
    extra_kw["max_length"] = 1024
if "max_prompt_length" in sig_params:
    extra_kw["max_prompt_length"] = 512

dpo_config = DPOConfig(
    output_dir="/content/smollm3-dpo-checkpoints",
    beta=0.1,
    learning_rate=5e-6,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    max_steps=80,
    gradient_checkpointing=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=20,
    bf16=use_bf16,
    fp16=False,
    report_to="none",
    **extra_kw,
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=dpo_config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    callbacks=[CleanMetricsCallback()],
)

if not use_bf16:
    for p in trainer.model.parameters():
        if p.requires_grad and p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float32)

t0 = time.time()
print(f"🚀 启动 80 步 LoRA DPO 偏好对齐 (pure_bf16={use_bf16}, beta=0.1, lr=5e-6)...", flush=True)
train_result = trainer.train()
final_eval = trainer.evaluate()
print(f"📊 最终验证集指标: {final_eval}", flush=True)

save_dir = "/content/unit2-smollm3-dpo-lora"
trainer.save_model(save_dir)
print(f"✅ DPO 对齐完成并已存盘至 {save_dir}！耗时: {(time.time() - t0)/60:.1f} 分钟", flush=True)
