import torch
import pandas as pd
from tqdm import tqdm

def generate_predictions(model, test_loader):
    """生成测试集预测"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    predictions = []
    
    with torch.no_grad():
        with tqdm(test_loader, desc='Generating predictions', unit='batch') as pbar:
            for images, _ in pbar:
                images = images.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                predictions.extend(predicted.cpu().numpy())
    
    return predictions

def create_submission(predictions, submission_file='submission.csv'):
    """创建提交文件"""
    # 创建DataFrame
    submission = pd.DataFrame({
        'ImageId': range(1, len(predictions) + 1),
        'Label': predictions
    })
    
    # 保存为CSV文件
    submission.to_csv(submission_file, index=False)
    print(f'Submission file created: {submission_file}')
    return submission