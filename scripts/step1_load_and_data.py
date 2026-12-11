import torch
from itertools import islice
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

print("[Step 1.1] 加载 SmolLM3 分词器与 ChatML 模板...", flush=True)
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("[Step 1.2] 4-bit 加载 SmolLM3-3B-Base（自动适配 L4 bf16 / T4 fp16）...", flush=True)
compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM3-3B-Base",
    quantization_config=bnb_config,
    dtype=compute_dtype,
    device_map="auto",
    low_cpu_mem_usage=True,
)

test_prompt = "Explain quantum computing in simple terms."
# 注意：此处仅把输入张量搬到 GPU 显存，直到调用 model.generate 才真正流进模型层计算
raw_inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    raw_out = model.generate(**raw_inputs, max_new_tokens=60, pad_token_id=tokenizer.pad_token_id)
print(f"\n--- [微调前 Base 模型续写结果] ---\n{tokenizer.decode(raw_out[0], skip_special_tokens=False)}\n", flush=True)

print("[Step 1.3] 流式抽取 600 条 SmolTalk2 对话数据（保留原生 messages 列）...", flush=True)
stream_ds = load_dataset(
    "HuggingFaceTB/smoltalk2",
    "SFT",
    split="smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
    streaming=True,
)
full_ds = Dataset.from_list(list(islice(stream_ds, 600))).select_columns(["messages"])
split_ds = full_ds.train_test_split(test_size=100, seed=42)
train_dataset, eval_dataset = split_ds["train"], split_ds["test"]
print(f"✅ 数据准备完毕 -> 训练集: {len(train_dataset)} | 验证集: {len(eval_dataset)}", flush=True)
