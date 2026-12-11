import time
import inspect
import torch
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

if isinstance(model, PeftModel):
    model = model.unload()

use_bf16 = torch.cuda.is_bf16_supported()
model = prepare_model_for_kbit_training(model)

# T4 防崩保护：清除残留 bfloat16 标记，避免 GradScaler 报错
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

len_kw = (
    {"max_length": 1024}
    if "max_length" in inspect.signature(SFTConfig).parameters
    else {"max_seq_length": 1024}
)

sft_config = SFTConfig(
    output_dir="/content/smollm3-sft-checkpoints",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    max_steps=60,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=20,
    bf16=use_bf16,
    fp16=False,
    report_to="none",
    **len_kw,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=sft_config,
)

if not use_bf16:
    for p in trainer.model.parameters():
        if p.requires_grad and p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float32)

t0 = time.time()
print(f"🚀 启动 60 步 QLoRA 微调 (bf16={use_bf16})...", flush=True)
trainer.train()
trainer.save_model("/content/unit1-smollm3-lora")
print(f"✅ 微调完成并已存盘！耗时: {(time.time() - t0)/60:.1f} 分钟", flush=True)
