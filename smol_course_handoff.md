# LLM 后训练实战交接文档 (`HANDOFF.md`)

> **项目定位**：打通 *Happy-LLM* 后训练核心理论与 Hugging Face `smol-course` (v2) 工程实践的标准化交接手册。本文件既可供开发者复盘查阅，也可直接作为上下文（或 `AGENTS.md` 参考）喂给本地 **Pi Coding Agent (`pi`)**，通过 `google-colab-cli` 全自动驱动云端 GPU 执行实验。

---

## 1. 学习进度全景与当前坐标

### 1.1 已掌握理论基座 (*Happy-LLM* Ch.4–Ch.8)
* **高效微调与掩码机制**：理解 Base vs. Instruct 边界、Chat Template 角色切分、SFT 标签中的 `-100` 梯度屏蔽机制（仅对 `assistant` 回复计算 Loss），以及 LoRA / QLoRA（4-bit `nf4` 量化 + 双重量化 + 低秩矩阵更新）显存优化原理。
* **强化学习与对齐前沿**：已掌握 **DPO**（免奖励模型直接偏好优化）、**GRPO**（组内相对奖励与规则判分）、**OPD**（在线逐步蒸馏）、**Search-R1**（带检索结果掩码的强化学习）及 **ReTool**（代码解释器工具执行与报错反馈闭环）。

### 1.2 `smol-course` 实战路线图
| 单元 | 主题 | 状态 | 关键产出 / 核心任务 |
| :--- | :--- | :--- | :--- |
| **Unit 1** | **Instruction Tuning (指令微调)** | **已完成训练，待本地 CLI 固化权重与最终推理留档** | `SmolLM3-3B-Base` 在 `SmolTalk2` 600 条子集上完成 60 步 QLoRA 微调，Loss 健康收敛 |
| **Unit 2** | **Evaluation (模型评估)** | 待开始 (Next) | 通用基准测试（Benchmarks）与自定义垂直领域评测（LLM-as-a-Judge） |
| **Unit 3** | **Preference Alignment (偏好对齐)** | 待开始 | 使用 `DPOTrainer` + 复用 `LoraConfig` 对齐人类偏好 |
| **Unit 4** | **Vision Language Models (多模态)** | 待开始 | `SmolVLM2` 视觉语言模型适配与微调 |
| **Unit 5** | **Reinforcement Learning (强化学习)** | 待开始 | 使用 `GRPOTrainer` 进行可验证奖励强化学习 (RLVR) |
| **Unit 6** | **Synthetic Data (合成数据)** | 待开始 | 垂直领域高质量指令与推理合成数据集构建 |

---

## 2. Unit 1 核心机制与踩坑沉淀（必读经验）

### 2.1 核心技术决策
1. **ChatML 模板与双模式开关**：
   * `SmolLM3-3B` 采用 `<|im_start|>` 与 `<|im_end|>`（Token ID `128012`）划分对话回合。
   * **关键参数铁律**：准备训练数据时 `add_generation_prompt=False`；推理生成时 `add_generation_prompt=True`。
   * **双模式推理**：通过 `apply_chat_template(..., enable_thinking=True/False)` 切换系统提示词中的 `/think` 与 `/no_think`，控制模型是否在回复前先生成 `<think>...</think>` 推理草稿。
2. **数据集流式切配与原生格式直喂**：
   * 针对几十 GB 的 `HuggingFaceTB/smoltalk2`（选定带思考草稿的 `smoltalk_everyday_convs_reasoning_Qwen3_32B_think` 切片），采用 `streaming=True` + `islice(600)` + `Dataset.from_list()` 三连招，3 秒内抽取 500 条训练集 + 100 条验证集。
   * **最佳实践**：**不要**手动 `map` 拍扁成 `"text"` 纯文本列！只保留原生 `"messages"` 列直喂 `SFTTrainer`（同时不在 `SFTConfig` 中指定 `dataset_text_field`），让训练器在后台自动套模板并构建掩码标签。
3. **`SFTConfig` 与 `LoraConfig` 双配置解耦**：
   * `SFTConfig`（来自 `trl`）管施工调度（学习率 `1e-4`、等效 Batch Size $2 \times 4 = 8$、序列长度 `1024`、步数 `60`）。
   * `LoraConfig`（来自 `peft`）管模型结构改造（`r=16, lora_alpha=32, target_modules="all-linear"`），后续可直接平移复用到 `DPOTrainer` 与 `GRPOTrainer`。
4. **生成终止机制**：
   * SFT 训练赋予模型在回答结束时高概率输出 `<|im_end|>` 的条件反射，同时外部 `model.generate()` 监测到 `eos_token_id == 128012` 立即物理切断循环，防止模型继续伪造下一轮 `user` 提问。

### 2.2 已排清的四大工程雷区
* **雷区 1（T4 显卡 `BFloat16` `GradScaler` 崩溃）**：
  * *现象*：`NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'`。
  * *根因*：`SmolLM3-3B-Base` 默认配置为 `bfloat16`，在不支持原生 `bf16` 的 T4 上开启 `fp16=True` 时，LoRA 参数被初始化为 `bfloat16`，触发 PyTorch `GradScaler` 报错。
  * *解法*：若有付费额度，**优先选用 `--gpu L4`**（24GB 显存，原生支持 `bf16=True`）；若使用 T4，则设 `fp16=False, bf16=False`，并将模型残留 `bfloat16` 参数统一转为 `float32`（详见下方兼容代码）。
* **雷区 2（`TRL` 版本参数重命名）**：新版 `SFTConfig` 将 `max_seq_length` 改名为 `max_length`，脚本中统一使用 `inspect.signature(SFTConfig)` 动态兼容。
* **雷区 3（匿名下载限速 12MB/s）**：未注入 `HF_TOKEN` 时下载 6.15GB 底座极慢；注入 `HF_TOKEN` 环境变量后可达 250MB/s。
* **雷区 4（网页端 Colab 闲置回收丢进度）**：彻底弃用网页端手动点格子的脆弱模式，全面切换为本地 **`pi` + `google-colab-cli`** 无头执行并直接拉回本地硬盘存档。

### 2.3 Unit 1 基准训练收敛指标（已验证）
在 500 条训练 / 100 条验证集上运行 60 步（约 1 Epoch，总计约 48.2 万 Tokens）的健康基线：
* **Step 20**：Training Loss `0.9039` | Validation Loss `0.8589` | Entropy `0.8974` | Token Acc `75.54%`
* **Step 40**：Training Loss `0.8001` | Validation Loss `0.7917` | Entropy `0.8304` | Token Acc `77.01%`
* **Step 60**：Training Loss `0.7922` | Validation Loss `0.7753` | Entropy `0.8078` | Token Acc `77.30%`

---

## 3. 本地工程环境架构：`pi` + `google-colab-cli`

### 3.1 一次性环境初始化
在本地终端（macOS / Linux / WSL2）执行：

```bash
# 1. 安装 Google Colab 官方 CLI
uv tool install google-colab-cli

# 2. 首次登录授权（弹出一次浏览器缓存 OAuth 凭证）
colab sessions

# 3. 将官方 colab-operator 技能安装进 Pi Coding Agent 全局目录
mkdir -p ~/.pi/agent/skills/colab-operator
colab skill > ~/.pi/agent/skills/colab-operator/SKILL.md
```

### 3.2 在 `pi` 中监控远端 GPU 的标准姿势
1. **展开实时输出**：`pi` 执行 `colab exec` 时，按 **`Ctrl+O`** 展开折叠面板实时查看进度条与 Loss。
2. **零 Token 旁路抽查（`!!` 前缀）**：
   * `!!colab status -s unit1` —— 查看内核状态（`IDLE` / `BUSY`）与 GPU 型号
   * `!!colab log -s unit1 -n 10` —— 查看最近 10 条内核执行事件
   * `!!colab usage` —— 查看剩余计算单元（Compute Units）与扣费速率
3. **`tmux` 分屏显卡仪表盘**：另开窗格执行 `colab ssh -s unit1 -- "watch -n 2 nvidia-smi"`。
4. **浏览器实时旁观（可选）**：执行 `colab url -s unit1 --open` 附着到同一个运行时查看显存条与文件树。

### 3.3 项目根目录 `AGENTS.md` 规范模板
将以下内容保存为本地项目根目录的 `AGENTS.md`，让 `pi` 严格遵守算力与存档纪律：

```markdown
# Colab Remote GPU Rules for Pi Agent
1. 优先使用 `L4` GPU 创建持久会话：`colab new -s <name> --gpu L4`（若 L4 库存不足再回退 `T4`）。
2. 利用 `colab exec -s <name> -f <script.py>` 跨文件保留远程 GPU 显存状态，严禁在后续步骤重复加载基础模型。
3. 严禁运行需要人工输入确认的交互式命令（如 `huggingface_hub.login()` 弹窗）；认证统一通过环境变量注入 `HF_TOKEN`。
4. 每次训练完成后，必须打包 LoRA 权重并通过 `colab download` 拉回本地 `./artifacts/` 目录。
5. 执行 `colab stop -s <name>` 销毁实例停表前，必须先运行 `colab log -s <name> -o ./artifacts/<name>_history.ipynb` 导出完整执行记录。
```

---

## 4. Unit 1 标准化模块脚本（可直接交由 CLI 执行）

在本地工作目录创建 `scripts/` 文件夹，放入以下 3 个自适应 T4/L4 精度的阶段脚本（它们共享同一个远程内核内存）：

### 4.1 `scripts/step1_load_and_data.py`（加载底座 + 裸测 + 流式抽数据）
```python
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
```

### 4.2 `scripts/step2_train.py`（60 步 QLoRA 微调 + 存档）
```python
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
```

### 4.3 `scripts/step3_eval.py`（直答模式 vs. 思考模式验收）
```python
import torch

trained_model = trainer.model
trained_model.eval()
trained_model.config.use_cache = True
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

messages = [{"role": "user", "content": "Explain quantum computing in simple terms."}]

for label, think_flag, max_tok in [
    ("测试 A：直答模式 (/no_think)", False, 150),
    ("测试 B：思考模式 (/think)", True, 300),
]:
    print(f"\n{'=' * 18} {label} {'=' * 18}", flush=True)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=think_flag
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(trained_model.device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        out = trained_model.generate(
            **inputs,
            max_new_tokens=max_tok,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = out[0][inputs["input_ids"].shape[1]:]
    print(tokenizer.decode(generated_ids, skip_special_tokens=False), flush=True)
```

---

## 5. 标准端到端执行流水线（一键跑通命令清单）

人工运行或由 `pi` 自动执行的完整命令序列：

```bash
mkdir -p ./artifacts

# 1. 拉起云端 L4 GPU 会话并极速安装依赖
colab new -s unit1 --gpu L4
colab install -s unit1 bitsandbytes trl peft accelerate datasets

# 2. （可选）注入本地 HF_TOKEN 开启满速下载通道
echo "import os; os.environ['HF_TOKEN'] = '$HF_TOKEN'" | colab exec -s unit1

# 3. 分阶段增量执行（显存对象全程保留，哪步需调参只重跑哪步）
colab exec -s unit1 -f scripts/step1_load_and_data.py
colab exec -s unit1 -f scripts/step2_train.py
colab exec -s unit1 -f scripts/step3_eval.py

# 4. 打包微调产出的 LoRA 适配器拉回本地电脑永久保存
colab ssh -s unit1 -- tar -czf /content/unit1_lora.tar.gz -C /content unit1-smollm3-lora
colab download -s unit1 /content/unit1_lora.tar.gz ./artifacts/unit1_lora.tar.gz

# 5. 导出完整交互轨迹为 .ipynb 报告并销毁远程机器停表
colab log -s unit1 -o ./artifacts/unit1_run_history.ipynb
colab stop -s unit1
```

---

## 6. 下一阶段接力指引（Next Steps）

1. **立即交接动作（Unit 1 收官）**：
   在本地目录启动 `pi`，直接输入：
   > *“请阅读当前目录下的 `HANDOFF.md`，按第 4、5 节的标准流程在 Colab L4 上跑完 Unit 1 的三个脚本，把微调后的 LoRA 权重和运行历史 `.ipynb` 拉回本地 `./artifacts/`，汇报直答模式与思考模式的对比结果后关停 Colab 会话。”*
2. **无缝进入 Unit 2（Model Evaluation 模型评估）**：
   * 使用 `./artifacts/unit1_lora.tar.gz`（或推送到 Hugging Face Hub），学习使用评测框架（如 `lighteval`）跑客观基准测试与自定义领域 Rubric（LLM-as-a-Judge）对比 Base、60 步 SFT 与官方 Instruct 模型的量化分差。
3. **进阶 Unit 3（DPO 偏好对齐）**：
   * 以 Unit 1 产出的 SFT 模型为起点，直接复用本交接文档中的 `LoraConfig`，无缝切换到 `DPOTrainer` 学习偏好数据（`chosen` vs. `rejected`）对齐。

---

## 7. 核心官方参考文档索引

* **课程主仓库 (`smol-course`)**：`https://github.com/huggingface/smol-course`
* **理论对照参考 (`Happy-LLM`)**：`https://github.com/datawhalechina/happy-llm`
* **Colab 官方 CLI 仓库**：`https://github.com/googlecolab/google-colab-cli`
* **Colab CLI 深度架构与原生 SSH 文档**：`https://github.com/googlecolab/google-colab-cli/tree/main/docs`
* **Agent 专用 `colab-operator` Skill 源码**：`https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md`
* **Hugging Face 官方 Agent 微调 Skills**：`https://github.com/huggingface/skills`