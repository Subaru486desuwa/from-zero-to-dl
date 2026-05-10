# 04 · LoRA 微调 Qwen

LoRA (Low-Rank Adaptation) 微调 Qwen 的最小可跑示例。peft + transformers。

## 文件

| 文件 | 用途 |
|---|---|
| `lora_qwen.py` | 训练脚本 |
| `test_qwen.py` | 推理测试 |

## 关键配置

略——见脚本顶部 `LoraConfig` / 模型 ID / dataset 路径。`lora_output/` 训练产物 `.gitignore` 已排除。

## 环境

```
torch  transformers  peft  datasets  accelerate
```

显存：3060Ti 8G 跑 Qwen-1.8B 量级 LoRA 是吃力的，建议 14B 以上模型在带 16G+ 卡的机器上跑。
