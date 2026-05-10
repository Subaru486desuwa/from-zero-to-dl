"""
LoRA 微调 Qwen2.5-0.5B 最小示例
=================================
用一个简单的指令跟随数据集，演示 LoRA 微调的完整流程。
"""

from __future__ import annotations

try:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"缺少依赖: {exc.name}\n"
        f"请改用 dl 环境运行，例如：\n"
        f"conda run -n dl python {__file__}"
    ) from exc


MODEL_NAME = "Qwen/Qwen2.5-0.5B"
OUTPUT_DIR = "./lora_output"


def pick_runtime() -> tuple[torch.device, torch.dtype, bool]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16, True
    return torch.device("cpu"), torch.float32, False


device, model_dtype, use_fp16 = pick_runtime()

# ========== 1. 加载基座模型和 tokenizer ==========
print(f"Loading tokenizer from {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Loading base model on {device} with dtype={model_dtype} ...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    dtype=model_dtype,
    low_cpu_mem_usage=True,
)
model.to(device)
model.config.use_cache = False

# ========== 2. 配置 LoRA ==========
# 训练时显式放到单设备上更稳，避免 device_map="auto" 带来的训练兼容性问题。
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ========== 3. 准备训练数据 ==========
train_data = [
    {"text": "问：什么是机器学习？\n答：机器学习是人工智能的一个分支，它让计算机能够从数据中学习规律，而不需要显式编程。"},
    {"text": "问：什么是深度学习？\n答：深度学习是机器学习的一个子领域，使用多层神经网络来学习数据的层次化表示。"},
    {"text": "问：什么是 LoRA？\n答：LoRA（Low-Rank Adaptation）是一种参数高效微调方法，通过在模型权重旁边添加低秩矩阵来适配新任务，只需训练很少的参数。"},
    {"text": "问：什么是 Transformer？\n答：Transformer 是一种基于自注意力机制的神经网络架构，是现代大语言模型的基础。"},
    {"text": "问：GPU 为什么适合深度学习？\n答：GPU 有大量并行计算核心，非常适合深度学习中大规模矩阵运算的需求。"},
]

dataset = Dataset.from_list(train_data)


def tokenize_fn(example: dict[str, str]) -> dict[str, list[int]]:
    tokens = tokenizer(
        example["text"],
        truncation=True,
        max_length=128,
        padding="max_length",
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens


tokenized_dataset = dataset.map(tokenize_fn, remove_columns=["text"])
tokenized_dataset.set_format("torch")

# ========== 4. 训练配置 ==========
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=use_fp16,
    report_to="none",
    remove_unused_columns=False,
)

# ========== 5. 开始训练 ==========
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

print("\nStarting LoRA training...")
trainer.train()

# ========== 6. 保存 LoRA 权重 ==========
model.save_pretrained(f"{OUTPUT_DIR}/lora_weights")
print(f"\nLoRA weights saved to {OUTPUT_DIR}/lora_weights")

# ========== 7. 测试推理 ==========
print("\n--- Testing inference ---")
model.eval()
prompt = "问：什么是 LoRA？\n答："
inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
)
print(response)
