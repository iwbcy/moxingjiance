import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from Model_Tools import train_model, test_model, LiTS25DDataset
from model.UNetpp import UNetpp

# 主函数
def main():
    # 数据集路径（修改为肿瘤数据集路径）
    preprocess_path = "E:/肝脏肿瘤分割/肝脏肿瘤分割原数据集/data/Tumor_preprocess"

    # 创建数据集
    full_dataset = LiTS25DDataset(preprocess_path)

    # 划分训练集和验证集 (80%训练, 20%验证)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,  # 根据模型复杂度和显存调整
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 初始化CBAM-ResUNet模型
    model = CBAMResUNet(in_channels=3)  # 输入通道数为3

    # 修改结果保存目录
    save_dir = "results_CBAMResUNet"

    # 训练模型
    train_model(model, train_loader, val_loader, num_epochs=20, lr=0.00001, save_dir=save_dir)

    # 测试模型
    test_model(model, val_loader)

if __name__ == "__main__":
    main()