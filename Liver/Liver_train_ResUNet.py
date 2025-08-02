import torch
from torch.utils.data import Dataset, DataLoader
from Model_Tools import train_model, test_model, LiTS25DDataset
from model.ResUNet import ResUNet


# 主函数
def main():
    # 数据集路径（修改为肿瘤数据集路径）
    preprocess_path = "C:\\Users\\oliver\\Desktop\\LiverSeg\\dataset_split\\preprocess"

    # 创建数据集
    full_dataset = LiTS25DDataset(preprocess_path)

    # 划分
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=4, 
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

    #
    model = ResUNet(in_channels=3)  # 输入通道数为3

    # 修改结果保存目录
    save_dir = "results_ResUNet"

    # 训练模型
    train_model(model, train_loader, val_loader, num_epochs=20, lr=0.001, save_dir=save_dir)

    # 测试模型
    test_model(model, val_loader)

if __name__ == "__main__":
    main()