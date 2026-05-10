"""
Deep Learning 工具库
===================
把反复使用的函数收集在这里，notebook 中一行导入即可：

    import sys
    sys.path.append('..')
    from utils import *

或者：
    from utils import load_data_fashion_mnist, train_epoch, evaluate_accuracy
"""

import torch
from torch import nn
import torchvision
from torch.utils import data
from torchvision import transforms
import matplotlib.pyplot as plt


# ============================================================
# 1. 数据集相关
# ============================================================

def synthetic_data(w, b, num_examples):
    """生成人工线性数据集: y = Xw + b + noise

    Args:
        w: 真实权重 (num_features,) 或 (num_features, 1)
        b: 真实偏置 (标量)
        num_examples: 样本数量

    Returns:
        (X, y): 特征矩阵和标签向量
    """
    X = torch.randn(num_examples, len(w))
    y = torch.matmul(X, w) + b
    y += torch.normal(0, 0.01, y.shape)
    return X, y.reshape(-1, 1)


def load_data_fashion_mnist(batch_size, resize=None, num_workers=4):
    """下载 Fashion-MNIST 数据集并返回 DataLoader

    Args:
        batch_size: 批量大小
        resize: 可选，调整图片尺寸（如 resize=224）
        num_workers: 数据加载线程数

    Returns:
        (train_iter, test_iter): 训练和测试的 DataLoader
    """
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)

    mnist_train = torchvision.datasets.FashionMNIST(
        root='../data', train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root='../data', train=False, transform=trans, download=True)

    return (data.DataLoader(mnist_train, batch_size, shuffle=True,
                            num_workers=num_workers),
            data.DataLoader(mnist_test, batch_size, shuffle=False,
                            num_workers=num_workers))


def get_fashion_mnist_labels(labels):
    """将 Fashion-MNIST 的数字标签转换为文字标签"""
    text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [text_labels[int(i)] for i in labels]


# ============================================================
# 2. 训练相关
# ============================================================

def accuracy(y_hat, y):
    """计算预测正确的样本数

    Args:
        y_hat: 模型输出 (batch, num_classes) 或 (batch,)
        y: 真实标签 (batch,)

    Returns:
        正确样本数（float）
    """
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)
    cmp = y_hat.type(y.dtype) == y
    return float(cmp.type(y.dtype).sum())


def evaluate_accuracy(net, data_iter):
    """计算模型在数据集上的准确率

    Args:
        net: 模型
        data_iter: DataLoader

    Returns:
        准确率（0~1 之间的 float）
    """
    if isinstance(net, nn.Module):
        net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in data_iter:
            correct += accuracy(net(X), y)
            total += y.numel()
    return correct / total


def train_epoch(net, train_iter, test_iter, loss, num_epochs, updater):
    """训练模型（分类任务通用）

    Args:
        net: 模型（nn.Module）
        train_iter: 训练数据 DataLoader
        test_iter: 测试数据 DataLoader
        loss: 损失函数
        num_epochs: 迭代轮数
        updater: 优化器

    Returns:
        history: dict，包含 train_loss, train_acc, test_acc
    """
    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}

    for epoch in range(num_epochs):
        if isinstance(net, nn.Module):
            net.train()
        total_loss, correct, total = 0.0, 0, 0

        for X, y in train_iter:
            l = loss(net(X), y)         # 1. 前向传播 + 损失
            updater.zero_grad()         # 2. 清零梯度
            l.backward()                # 3. 反向传播
            updater.step()              # 4. 更新参数

            total_loss += float(l) * len(y)
            correct += accuracy(net(X), y)
            total += y.numel()

        train_loss = total_loss / total
        train_acc = correct / total
        test_acc = evaluate_accuracy(net, test_iter)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        if (epoch + 1) % max(1, num_epochs // 5) == 0 or epoch == 0:
            print(f'epoch {epoch+1:3d}, '
                  f'train_loss {train_loss:.4f}, '
                  f'train_acc {train_acc:.4f}, '
                  f'test_acc {test_acc:.4f}')

    return history


# ============================================================
# 3. 可视化相关
# ============================================================

def plot_training_history(history, title='Training Progress'):
    """绘制训练过程的双轴折线图（左 loss，右 accuracy）

    Args:
        history: train_epoch 返回的 dict
        title: 图表标题
    """
    epochs = range(1, len(history['train_loss']) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # 左轴：loss
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='tab:red')
    ax1.plot(epochs, history['train_loss'], 'o-', color='tab:red',
             label='train_loss', markersize=3)
    ax1.tick_params(axis='y', labelcolor='tab:red')

    # 右轴：accuracy
    ax2 = ax1.twinx()
    ax2.set_ylabel('Accuracy', color='tab:blue')
    ax2.plot(epochs, history['train_acc'], 's-', color='tab:blue',
             label='train_acc', markersize=3)
    ax2.plot(epochs, history['test_acc'], '^--', color='tab:green',
             label='test_acc', markersize=3)
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def predict_and_show(net, test_iter, n=10):
    """随机展示 n 张预测结果

    Args:
        net: 训练好的模型
        test_iter: 测试 DataLoader
        n: 展示图片数量
    """
    for X, y in test_iter:
        break
    trues = get_fashion_mnist_labels(y)
    preds = get_fashion_mnist_labels(net(X).argmax(axis=1))

    fig, axes = plt.subplots(1, n, figsize=(n * 1.5, 2))
    for i, ax in enumerate(axes):
        ax.imshow(X[i].reshape(28, 28).numpy(), cmap='gray')
        color = 'green' if trues[i] == preds[i] else 'red'
        ax.set_title(f'{preds[i]}', color=color, fontsize=10)
        ax.axis('off')
    plt.tight_layout()
    plt.show()


# ============================================================
# 4. 权重初始化
# ============================================================

def init_weights(m):
    """Xavier 均匀初始化（适用于大部分网络）"""
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
