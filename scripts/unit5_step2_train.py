import inspect
import os
import re
import time

os.environ["COLUMNS"] = "240"

import torch
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

STRICT_FULL_RE = re.compile(
    r"^\s*<think>\s*(.+?)\s*</think>\s*<answer>\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*</answer>\s*$",
    re.DOTALL,
)
ANSWER_SLOT_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
SINGLE_NUMBER_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_completion_text(comp) -> str:
    if isinstance(comp, list) and comp and isinstance(comp[0], dict):
        return str(comp[0].get("content", ""))
    return str(comp)


def strict_format_reward(completions, **kwargs) -> list[float]:
    scores: list[float] = []
    for comp in completions:
        text = extract_completion_text(comp)
        n_think_open = text.count("<think>")
        n_think_close = text.count("</think>")
        n_ans_open = text.count("<answer>")
        n_ans_close = text.count("</answer>")

        if n_think_open > 1 or n_think_close > 1 or n_ans_open > 1 or n_ans_close > 1:
            scores.append(0.0)
            continue

        m_strict = STRICT_FULL_RE.match(text)
        if m_strict and len(m_strict.group(1).strip()) >= 8:
            scores.append(0.5)
            continue

        has_single_think = (
            n_think_open == 1
            and n_think_close == 1
            and text.find("<think>") < text.find("</think>")
        )
        has_single_ans = (
            n_ans_open == 1
            and n_ans_close == 1
            and text.find("<answer>") < text.find("</answer>")
        )

        if has_single_think and has_single_ans and text.find("</think>") < text.find("<answer>"):
            scores.append(0.35)
        elif has_single_think:
            scores.append(0.15)
        elif has_single_ans:
            scores.append(0.10)
        else:
            scores.append(0.0)
    return scores


def exact_math_reward(completions, gold_answer, **kwargs) -> list[float]:
    scores: list[float] = []
    for comp, gold_str in zip(completions, gold_answer):
        text = extract_completion_text(comp)
        if text.count("<answer>") != 1 or text.count("</answer>") != 1:
            scores.append(0.0)
            continue
        if text.count("<think>") > 1 or text.count("</think>") > 1:
            scores.append(0.0)
            continue

        slot_match = ANSWER_SLOT_RE.search(text)
        if not slot_match:
            scores.append(0.0)
            continue

        slot_body = slot_match.group(1).strip()
        nums = SINGLE_NUMBER_RE.findall(slot_body)
        if len(nums) != 1:
            scores.append(0.0)
            continue

        try:
            pred_val = float(nums[0].replace(",", ""))
            gold_val = float(str(gold_str).replace(",", ""))
        except ValueError:
            scores.append(0.0)
            continue

        if abs(pred_val - gold_val) > 1e-4:
            scores.append(0.0)
        elif slot_body == nums[0]:
            scores.append(1.0)
        else:
            scores.append(0.75)
    return scores


hack_probes = [
    "<think>Let me guess every number: 10, 24, 48, 72, 96.</think> The answer is 72.",
    "<think>step</think><answer>24</answer><answer>72</answer>",
    "<think>48 / 2 = 24 clips in May.\n48 + 24 = 72 total clips.</think>\n<answer>72</answer>",
]
print(
    "[防作弊单测核验] 裸刷数字串 / 双标签作弊 / 标准单槽位 -> "
    f"format={strict_format_reward(hack_probes)} | "
    f"math={exact_math_reward(hack_probes, ['72', '72', '72'])}",
    flush=True,
)


class CleanGRPOMetricsCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "reward" not in logs:
            return
        step = state.global_step
        fmt_r = logs.get("rewards/strict_format_reward/mean", 0.0)
        math_r = logs.get("rewards/exact_math_reward/mean", 0.0)
        zero_std = logs.get("frac_reward_zero_std", 0.0)
        mean_len = logs.get("completions/mean_length", 0.0)
        clipped = logs.get("completions/clipped_ratio", 0.0)
        kl_val = logs.get("kl", 0.0)
        print(
            f"\n[GRPO Step {step:>2}/35] reward={logs['reward']:.3f} (fmt={fmt_r:.3f}, math={math_r:.3f}) | "
            f"zero_std={zero_std:.1%} | len={mean_len:.0f} (clip={clipped:.1%}) | kl={kl_val:.4f}",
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

sig_params = inspect.signature(GRPOConfig).parameters
extra_kw = {}
if "max_prompt_length" in sig_params:
    extra_kw["max_prompt_length"] = 256
if "use_vllm" in sig_params:
    extra_kw["use_vllm"] = False

grpo_config = GRPOConfig(
    output_dir="/content/smollm3-grpo-checkpoints",
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_steps=4,
    beta=0.04,
    num_generations=4,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    max_completion_length=224,
    temperature=0.9,
    max_steps=35,
    gradient_checkpointing=True,
    optim="adamw_torch_fused",
    logging_steps=5,
    save_strategy="no",
    bf16=use_bf16,
    fp16=False,
    report_to="none",
    **extra_kw,
)

trainer = GRPOTrainer(
    model=model,
    reward_funcs=[strict_format_reward, exact_math_reward],
    args=grpo_config,
    train_dataset=train_dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    callbacks=[CleanGRPOMetricsCallback()],
)

if not use_bf16:
    for p in trainer.model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)

trainer.model.print_trainable_parameters()

t0 = time.time()
print(
    f"🚀 启动 35 步在线 GRPO 强化学习 (G=4 组内相对优势, 共 70 题 x 4 = 280 次在线采样, beta=0.04, lr=5e-5)...",
    flush=True,
)
trainer.train()

save_dir = "/content/unit5-smollm3-grpo-lora"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"✅ GRPO 强化学习完成并存盘至 {save_dir}！耗时: {(time.time() - t0) / 60:.1f} 分钟", flush=True)
