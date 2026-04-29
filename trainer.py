import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

def train_model(model, train_loader, val_loader, num_epochs=10, learning_rate=0.001, model_save_path='model.pth'):
    """训练模型"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 记录loss和accuracy
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    # 训练循环
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # 使用tqdm显示进度
        with tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', unit='batch') as pbar:
            for images, labels in pbar:
                # 移动数据到设备
                images = images.to(device)
                labels = labels.to(device)
                
                # 清零梯度
                optimizer.zero_grad()
                
                # 前向传播
                outputs = model(images)
                
                # 计算损失
                loss = criterion(outputs, labels)
                
                # 反向传播
                loss.backward()
                
                # 更新参数
                optimizer.step()
                
                # 计算统计信息
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # 更新进度条
                pbar.set_postfix({
                    'loss': running_loss / (pbar.n + 1),
                    'accuracy': 100 * correct / total
                })
        
        # 计算训练集的loss和accuracy
        train_epoch_loss = running_loss / len(train_loader)
        train_epoch_acc = 100 * correct / total
        train_losses.append(train_epoch_loss)
        train_accuracies.append(train_epoch_acc)
        
        # 验证阶段
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        # 计算验证集的loss和accuracy
        val_epoch_loss = val_running_loss / len(val_loader)
        val_epoch_acc = 100 * val_correct / val_total
        val_losses.append(val_epoch_loss)
        val_accuracies.append(val_epoch_acc)
        
        # 打印每个epoch的结果
        print(f'Epoch {epoch+1}/{num_epochs}, ')
        print(f'Train Loss: {train_epoch_loss:.4f}, Train Accuracy: {train_epoch_acc:.2f}%')
        print(f'Val Loss: {val_epoch_loss:.4f}, Val Accuracy: {val_epoch_acc:.2f}%')
        print('-' * 60)
    
    # 保存模型
    torch.save(model.state_dict(), model_save_path)
    print(f'Model saved to {model_save_path}')
    
    # 返回训练结果
    return model, train_losses, val_losses, train_accuracies, val_accuracies

def evaluate_model(model, test_loader):
    """评估模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f'Evaluation Accuracy: {accuracy:.2f}%')
    return accuracy