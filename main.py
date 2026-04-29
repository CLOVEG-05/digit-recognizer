import os
# 解决OpenMP库冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import matplotlib.pyplot as plt
from data_loader import get_data_loaders
from model import get_model
from trainer import train_model
from predictor import generate_predictions, create_submission

if __name__ == '__main__':
    print('=== MNIST Digit Recognizer ===')
    
    # 1. 加载数据
    print('Loading data...')
    train_loader, val_loader, test_loader = get_data_loaders(batch_size=64, val_split=0.1)
    print(f'Training batches: {len(train_loader)}')
    print(f'Validation batches: {len(val_loader)}')
    print(f'Test batches: {len(test_loader)}')
    
    # 2. 初始化模型
    print('Initializing model...')
    model = get_model()
    print(model)
    
    # 3. 训练模型
    print('Training model...')
    trained_model, train_losses, val_losses, train_accuracies, val_accuracies = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=10,
        learning_rate=0.001,
        model_save_path='model.pth'
    )
    
    # 4. 绘制loss和accuracy变化图
    print('Plotting training and validation loss...')
    epochs = range(1, len(train_losses) + 1)
    
    # 绘制loss变化图
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # 绘制accuracy变化图
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, 'b-', label='Training Accuracy')
    plt.plot(epochs, val_accuracies, 'r-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('loss_accuracy_plot.png')
    print('Plot saved as loss_accuracy_plot.png')
    
    # 5. 生成预测
    print('Generating predictions...')
    predictions = generate_predictions(
        model=trained_model,
        test_loader=test_loader
    )
    
    # 6. 创建提交文件
    print('Creating submission file...')
    submission = create_submission(predictions)
    print('Submission file created successfully!')
    print('First 10 predictions:')
    print(submission.head(10))