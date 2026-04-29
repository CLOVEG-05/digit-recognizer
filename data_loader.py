import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class MNISTDataset(Dataset):
    def __init__(self, csv_file, transform=None, is_test=False):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.is_test = is_test
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        if self.is_test:
            # 测试集只有像素数据
            pixels = self.data.iloc[idx].values.astype(np.float32)
            image = pixels.reshape(28, 28, 1)  # (H, W, C)
            label = -1  # 测试集无标签
        else:
            # 训练集包含标签和像素数据
            label = self.data.iloc[idx, 0]
            pixels = self.data.iloc[idx, 1:].values.astype(np.float32)
            image = pixels.reshape(28, 28, 1)  # (H, W, C)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_transforms():
    return transforms.Compose([
        transforms.ToTensor(),  # 转换为张量并归一化到[0,1]
        transforms.Normalize((0.5,), (0.5,))  # 归一化到[-1,1]
    ])

def get_data_loaders(batch_size=64, val_split=0.1):
    transform = get_transforms()
    
    # 训练数据集
    train_dataset = MNISTDataset(
        csv_file='train.csv',
        transform=transform,
        is_test=False
    )
    
    # 测试数据集
    test_dataset = MNISTDataset(
        csv_file='test.csv',
        transform=transform,
        is_test=True
    )
    
    # 划分训练集和验证集
    from torch.utils.data import random_split
    val_size = int(len(train_dataset) * val_split)
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size])
    
    # 数据加载器
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Windows系统建议设置为0
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, test_loader