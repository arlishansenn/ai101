import os
from pathlib import Path
import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

token_file = Path("/content/.hf_token")
if token_file.exists():
    os.environ["HF_TOKEN"] = token_file.read_text().strip()
    token_file.unlink()

assert os.environ.get("HF_TOKEN", "").startswith("hf_"), "Missing HF_TOKEN in kernel environment"

if torch.cuda.is_available():
    gpu_props = torch.cuda.get_device_properties(0)
    print(f"[GPU 硬件核验] {torch.cuda.get_device_name(0)} ({gpu_props.total_memory / 1e9:.1f} GB VRAM)", flush=True)

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
SYSTEM_MESSAGE = (
    "You are a Vision Language Model specialized in interpreting visual data from chart images. "
    "Analyze the provided chart image and respond to queries with concise answers, usually a single word, "
    "number, or short phrase. Avoid additional explanation."
)


def build_vlm_messages(query: str, answer: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_MESSAGE}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": query},
            ],
        },
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


print(f"[Unit 3 · Step 1.1] 加载 {MODEL_ID} AutoProcessor...", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.image_processor.size = {"longest_edge": 768}

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
if use_bf16:
    print(f"[Unit 3 · Step 1.2] L4/Ampere 检测通过 -> 纯 16-bit bfloat16 加载 {MODEL_ID}...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
else:
    print(f"[Unit 3 · Step 1.2] T4 回退模式 -> 4-bit nf4 加载 {MODEL_ID}...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
model.config.get_text_config().pad_token_id = pad_id
model.generation_config.pad_token_id = pad_id

print("[Unit 3 · Step 1.3] 流式抽取 HuggingFaceM4/ChartQA 训练与验证样本...", flush=True)
train_stream = load_dataset("HuggingFaceM4/ChartQA", split="train", streaming=True)
val_stream = load_dataset("HuggingFaceM4/ChartQA", split="val", streaming=True)

train_records = []
for row in train_stream:
    if row.get("image") is not None and row.get("label"):
        train_records.append(
            {
                "image": row["image"].convert("RGB"),
                "query": str(row["query"]).strip(),
                "answer": str(row["label"][0]).strip(),
            }
        )
    if len(train_records) >= 480:
        break

eval_records = []
for row in val_stream:
    if row.get("image") is not None and row.get("label"):
        eval_records.append(
            {
                "image": row["image"].convert("RGB"),
                "query": str(row["query"]).strip(),
                "answer": str(row["label"][0]).strip(),
            }
        )
    if len(eval_records) >= 48:
        break

train_dataset = Dataset.from_list(train_records)
eval_dataset = Dataset.from_list(eval_records)

sample0 = train_dataset[0]
probe_prompt = processor.apply_chat_template(build_vlm_messages(sample0["query"]), add_generation_prompt=True)
probe_inputs = processor(images=[sample0["image"]], text=[probe_prompt], return_tensors="pt")
image_token_id = model.config.image_token_id
num_img_tokens = int((probe_inputs["input_ids"][0] == image_token_id).sum().item())
num_tiles = int(probe_inputs["pixel_values"].shape[1])

print(
    f"[架构张量核验] pixel_values={tuple(probe_inputs['pixel_values'].shape)} "
    f"({num_tiles} 图块 x 81 = {num_img_tokens} 个 <image> 槽位, token_id={image_token_id}) | "
    f"text hidden_size={model.config.text_config.hidden_size} | "
    f"GPU 显存占用={torch.cuda.memory_allocated() / 1e9:.2f} GB",
    flush=True,
)
print(f"✅ ChartQA Dataset 就绪 -> 训练集: {len(train_dataset)} 条 | 验证集: {len(eval_dataset)} 条", flush=True)
