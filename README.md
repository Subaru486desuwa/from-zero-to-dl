# From Zero to DL

> 从 matplotlib 到 deep learning 的学习路径记录 · 中文笔记 · 入门到能独立做研究的学习历程

这不是原创教程，是我跟 [《动手学深度学习》(d2l-zh)](https://zh.d2l.ai/) / scikit-learn / 各类 Kaggle baseline 学习时的代码 + 中文笔记 + 踩坑记录。如果你也在入门 ML / DL，这条线路也许能给你做参考。

## 目录

| 阶段 | 内容 | 主要参考 |
|---|---|---|
| [01_data_viz_and_pandas](01_data_viz_and_pandas/) | matplotlib / numpy / pandas 基础 | — |
| [02_sklearn_ml](02_sklearn_ml/) | sklearn 经典 ML：iris / 决策树 / 随机森林 / 逻辑回归 / 欠过拟合 | sklearn 官方 + B 站课程 |
| [03_dl_pytorch_d2l](03_dl_pytorch_d2l/) | 线性回归 → MLP → CNN → 经典架构 → 检测 / 分割 → Attention → Transformer → ViT → BERT | d2l-zh |
| [04_lora_finetune](04_lora_finetune/) | LoRA 微调 Qwen | peft / transformers |
| [05_kaggle](05_kaggle/) | Digit Recognizer / Titanic / House Prices / Playground S6E4 灌溉预测 | Kaggle |
| [06_data_analysis_rfm](06_data_analysis_rfm/) | 客户价值 RFM 分析（小项目） | — |

## 关于我

- 方向：音频深度学习
- 这个仓库是入门到能独立做研究之前的学习历程沉淀，**不包含**目前在做的研究项目代码

## 数据集

为节省体积，原始数据集**不进 repo**。每个章节 README 会写明数据来源 / 下载地址 / 放置路径。

## License

MIT — 学习笔记和代码自由参考使用，引用 d2l / sklearn 等原始教程时请遵守对应来源的协议。
