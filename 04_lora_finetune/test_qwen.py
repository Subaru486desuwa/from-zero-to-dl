from __future__ import annotations

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"缺少依赖: {exc.name}\n"
        f"请改用 dl 环境运行，例如：\n"
        f"conda run -n dl python {__file__}"
    ) from exc


MODEL_NAME = "Qwen/Qwen2.5-0.5B"


def pick_runtime() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


device, model_dtype = pick_runtime()

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Loading model on {device} with dtype={model_dtype} ...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    dtype=model_dtype,
    low_cpu_mem_usage=True,
).to(device)
model.eval()
print(f"Model loaded on {model.device}")

prompts = [
    "什么是深度学习？",
    "用Python写一个快速排序",
    "地球到月球的距离是多少？",
]

for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n问：{prompt}")
    print(f"答：{answer}")
    print("---")
