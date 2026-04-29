import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        
        # 第一层卷积
        self.conv1 = nn.Conv2d(
            in_channels=1,      # 输入通道数（灰度图像）
            out_channels=32,     # 输出通道数
            kernel_size=3,       # 卷积核大小
            stride=1,            # 步长
            padding=1            #  padding
        )
        # 最大池化
        self.pool1 = nn.MaxPool2d(
            kernel_size=2,       # 池化核大小
            stride=2             # 步长
        )
        
        # 第二层卷积
        self.conv2 = nn.Conv2d(
            in_channels=32,      # 输入通道数
            out_channels=64,     # 输出通道数
            kernel_size=3,       # 卷积核大小
            stride=1,            # 步长
            padding=1            #  padding
        )
        # 最大池化
        self.pool2 = nn.MaxPool2d(
            kernel_size=2,       # 池化核大小
            stride=2             # 步长
        )
        
        # 全连接层
        self.fc1 = nn.Linear(
            in_features=64 * 7 * 7,  # 输入特征数（64通道，7x7大小）
            out_features=128         # 输出特征数
        )
        
        # 输出层
        self.fc2 = nn.Linear(
            in_features=128,         # 输入特征数
            out_features=10          # 输出特征数（10个数字类别）
        )
    
    def forward(self, x):
        # 前向传播
        x = F.relu(self.conv1(x))   # 卷积层1 + ReLU激活
        x = self.pool1(x)            # 池化层1
        
        x = F.relu(self.conv2(x))   # 卷积层2 + ReLU激活
        x = self.pool2(x)            # 池化层2
        
        x = x.view(-1, 64 * 7 * 7)   # 展平为一维向量
        x = F.relu(self.fc1(x))      # 全连接层1 + ReLU激活
        x = self.fc2(x)              # 输出层
        
        return x

def get_model():
    """获取模型实例"""
    model = CNNModel()
    # 移动到可用的设备（GPU或CPU）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    return model