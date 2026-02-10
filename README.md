# Transformer News Classification (4 Classes)

使用 Transformer 模型对 AG News 进行 4 类新闻分类。

## 项目结构

```
├── src/
│   └── train_transformer.py   # 训练脚本
├── results/                   # 训练结果
├── best_model/               # 保存的模型
├── requirements.txt          # 依赖
└── README.md
```

## 数据集

- **数据集**: AG News
- **任务**: 4 类新闻分类
- **类别**:
  - 0: World (世界)
  - 1: Sports (体育)
  - 2: Business (商业)
  - 3: Sci/Tech (科技)

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行训练
python src/train_transformer.py
```

## 模型

- **模型**: DistilBERT (distilbert-base-uncased)
- **类别数**: 4

## 预期结果

| 指标 | 预期 |
|------|------|
| 准确率 | 90-94% |
| F1 Score | 90-94% |

## 依赖

- torch>=2.0.0
- transformers>=4.30.0
- datasets>=2.14.0
- scikit-learn>=1.3.0
- numpy>=1.24.0
