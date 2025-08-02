import torch
import os
import sys
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm  # 导入tqdm进度条

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 现在可以导入根目录中的模块
from Model_Tools import train_model, test_model, LiTS25DDataset
# 导入轻量级UNet++模型
from model.unetpp_light import UNet as UNetPlusPlus

# 主函数
def main():
    # 数据集路径（修改为肿瘤数据集路径）
    preprocess_path = "C:\\Users\\oliver\\Desktop\\LiverSeg\\dataset_split\\preprocess"

    # 创建数据集
    full_dataset = LiTS25DDataset(preprocess_path)

    # 划分训练集和验证集 
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    # 创建数据加载器 - 增大batch_size和优化数据加载
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,  
        shuffle=True,
        num_workers=6,  
        pin_memory=True,
        persistent_workers=True, 
        prefetch_factor=2  
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,  # 验证集可以使用更大的batch size
        shuffle=False,
        num_workers=6,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )

    
    # 直接初始化UNet++模型，不使用Sigmoid包装器
    # 因为我们将使用BCEWithLogitsLoss，它内置了Sigmoid函数
    model = UNetPlusPlus(n_channels=3, n_classes=1)

    # 修改结果保存目录
    save_dir = "results_UNet++"
    os.makedirs(save_dir, exist_ok=True)
    
    def train_model_standard(model, train_loader, val_loader, num_epochs=20, lr=0.001, save_dir="./results", checkpoint_interval=5):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        # 创建优化器
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        # 使用BCEWithLogitsLoss，它内置了Sigmoid函数
        criterion = nn.BCEWithLogitsLoss()
        
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
        
        # 加载检查点（如果存在）
        start_epoch = 0
        best_val_loss = float('inf')
        checkpoint_path = os.path.join(save_dir, "checkpoint.pth")
        
        if os.path.exists(checkpoint_path):
            print(f"从检查点恢复训练: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path)
            model.load_state_dict(checkpoint['model_state'])
            optimizer.load_state_dict(checkpoint['optimizer_state'])
            scheduler.load_state_dict(checkpoint['scheduler_state'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
            print(f"恢复训练: 从第 {start_epoch} 轮开始")
        
        # 训练循环
        for epoch in range(start_epoch, num_epochs):
            # 训练阶段
            model.train()
            train_loss = 0.0
            train_batches = 0
            
            # 显示进度
            print(f"Epoch {epoch+1}/{num_epochs} - 训练中...")
            # 使用tqdm显示训练进度条
            for inputs, labels in tqdm(train_loader, desc=f"Training Epoch {epoch+1}"):
                inputs, labels = inputs.to(device), labels.to(device)
                
                # 清零梯度
                optimizer.zero_grad()
                
                # 前向传播
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                # 反向传播和优化
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_batches += 1
            
            # 计算平均训练损失
            avg_train_loss = train_loss / train_batches
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            val_batches = 0
            
            print(f"Epoch {epoch+1}/{num_epochs} - 验证中...")
            with torch.no_grad():
                # 使用tqdm显示验证进度条
                for inputs, labels in tqdm(val_loader, desc=f"Validation Epoch {epoch+1}"):
                    inputs, labels = inputs.to(device), labels.to(device)
                    
                    # 前向传播
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    val_batches += 1
            
            # 计算平均验证损失
            avg_val_loss = val_loss / val_batches
            
            # 更新学习率调度器
            scheduler.step(avg_val_loss)
            
            # 打印训练信息
            print(f"Epoch {epoch+1}/{num_epochs} - 训练损失: {avg_train_loss:.4f}, 验证损失: {avg_val_loss:.4f}")
            
            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), os.path.join(save_dir, "best_model_2d.pth"))
                print(f"保存最佳模型，验证损失: {best_val_loss:.4f}")
            
            # 定期保存检查点
            if (epoch + 1) % checkpoint_interval == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict(),
                    'best_val_loss': best_val_loss
                }
                torch.save(checkpoint, checkpoint_path)
                print(f"保存检查点: {checkpoint_path}")
    
    # 使用标准训练模型
    train_model_standard(model, train_loader, val_loader, 
                       num_epochs=20, 
                       lr=0.001, 
                       save_dir=save_dir, 
                       checkpoint_interval=1)  # 每个epoch都保存检查点

    # 测试模型
    test_model(model, val_loader)

if __name__ == "__main__":
    main()