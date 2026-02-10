"""
Transformer News Classification (4 Classes)
=======================================
使用 Transformer 模型对 AG News 进行 4 类新闻分类
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, 
                         AutoModelForSequenceClassification,
                         Trainer, 
                         TrainingArguments,
                         EarlyStoppingCallback)
from datasets import load_dataset
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# 配置
MODEL_NAME = 'distilbert-base-uncased'  # 轻量级 BERT
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LENGTH = 256

# 标签映射
LABEL_MAP = {
    0: 'World',
    1: 'Sports', 
    2: 'Business',
    3: 'Sci/Tech'
}

def compute_metrics(eval_pred):
    """计算评估指标"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    return {'accuracy': acc, 'f1': f1}

class NewsDataset(Dataset):
    """新闻数据集"""
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    
    def __len__(self):
        return len(self.labels)

def main():
    print("="*60)
    print("Transformer News Classification (4 Classes)")
    print("="*60)
    print("\n标签映射:")
    for k, v in LABEL_MAP.items():
        print(f"  {k}: {v}")
    
    # 1. 加载数据
    print("\n[1/5] 加载 AG News 数据集...")
    dataset = load_dataset('ag_news')
    print(f"训练集大小: {len(dataset['train'])}")
    print(f"测试集大小: {len(dataset['test'])}")
    
    # 2. 加载 Tokenizer 和 Model
    print(f"\n[2/5] 加载模型: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=4  # 4 类新闻
    )
    
    # 3. 数据预处理
    print("\n[3/5] 数据预处理...")
    
    # 训练集（用全部 12 万条）
    train_texts = [x['text'] for x in dataset['train']]
    train_labels = [x['label'] for x in dataset['train']]
    
    # 测试集（用 1 万条）
    test_texts = [x['text'] for x in dataset['test'][:10000]]
    test_labels = [x['label'] for x in dataset['test'][:10000]]
    
    print(f"实际训练样本: {len(train_texts)}")
    print(f"实际测试样本: {len(test_texts)}")
    
    # Tokenize
    train_encodings = tokenizer(
        train_texts, 
        truncation=True, 
        padding=True, 
        max_length=MAX_LENGTH
    )
    test_encodings = tokenizer(
        test_texts, 
        truncation=True, 
        padding=True, 
        max_length=MAX_LENGTH
    )
    
    # 创建 Dataset
    train_dataset = NewsDataset(train_encodings, train_labels)
    test_dataset = NewsDataset(test_encodings, test_labels)
    
    # 4. 训练配置
    print("\n[4/5] 配置训练参数...")
    
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=500,
        weight_decay=0.01,
        learning_rate=LEARNING_RATE,
        logging_dir='./logs',
        logging_steps=500,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        greater_is_better=True,
        report_to='none',
        save_total_limit=2,
    )
    
    # 5. 开始训练
    print("\n[5/5] 开始训练...")
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    
    trainer.train()
    
    # 6. 评估
    print("\n" + "="*60)
    print("评估结果")
    print("="*60)
    
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds, average='weighted')
    
    print(f"\n测试集准确率: {acc:.4f}")
    print(f"测试集 F1 Score: {f1:.4f}")
    
    print("\n分类报告:")
    print(classification_report(
        test_labels, preds, 
        target_names=[LABEL_MAP[i] for i in range(4)]
    ))
    
    # 7. 保存模型
    model.save_pretrained('./best_model')
    tokenizer.save_pretrained('./best_model')
    print(f"\n模型已保存: ./best_model")
    
    print("\n" + "="*60)
    print("完成！")
    print("="*60)

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    main()
