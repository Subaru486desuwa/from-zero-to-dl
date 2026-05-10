# 03 · 深度学习 (PyTorch + d2l-zh)

跟学 [《动手学深度学习》(d2l-zh) PyTorch 版](https://zh.d2l.ai/) 的全部代码 + 个人理解 + 踩坑笔记。

## Notebook 路径

线性回归 → softmax → MLP → CNN → 经典架构 → 数据增广 → 微调 → 检测 → 分割 → 序列模型 → Attention → Transformer → ViT → BERT

| 阶段 | Notebook |
|---|---|
| 线性回归 | `01_linear_regression{,_concise,_practice}.ipynb` |
| Softmax | `02_softmax_regression{,_concise}.ipynb` |
| MLP | `03_mlp_constructure.ipynb`, `03-01_perceptron.ipynb`, `03-02_mlp.ipynb` ~ `03-06_mlp_choosing_model.ipynb`（含权重衰减 / dropout / 数值稳定 / 模型选择） |
| PyTorch 基础 | `04_pytorch基础.ipynb` |
| CNN | `05_CNN基础.ipynb`, `05_LeNet.ipynb` |
| 经典架构 | `06-1_AlexNet` / `06-2_VGG` / `06-3_NiN` / `06-4_GoogLeNet` / `06-5_BatchNorm` / `06-6_ResNet` |
| CV 应用 | `07_数据增广` / `08_微调` |
| 目标检测 | `09_锚框` / `10_目标检测算法` |
| 语义分割 | `11_转置卷积` / `12_FCN` |
| 序列模型 | `13_序列模型概览` |
| Attention | `14-01_Attention_Mechanism` / `14-02-attention_score` / `14-03_Self_Attention` |
| Seq2seq + Transformer | `15-01_seq2seq` / `15-02_transformer` |
| ViT | `16_ViT_CIFAR10` |
| BERT | `17-01_BERT` / `17-02_BERT_finetune` |
| Kaggle 实战 | `kaggle_house_price.ipynb` / `classify-leaves.ipynb` / `california_house_pirce.ipynb` |

## 工具库

`src/utils.py` —— d2l 风格的训练工具函数（synthetic_data / load_data_fashion_mnist / train_epoch / evaluate_accuracy 等），各 notebook 用 `sys.path.append('..'); from src.utils import *` 导入。

`src/GPU_tester.py` —— 3 行测试 CUDA 可用性。

## 数据集

各 ipynb 用到的数据集都在跑的时候自动下载到 `../data/`（不进 repo），常见有 FashionMNIST / CIFAR-10 / VOC / classify-leaves / kaggle_house。`.gitignore` 已排除。
