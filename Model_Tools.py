import os
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from matplotlib import pyplot as plt
from torch.utils.data import Dataset
from tqdm import tqdm
import nibabel as nib

from Liver.scSE_UNet2D import scSE_UNet2D
from Tumor.CBAMResUNet import CBAMResUNet


#数据集加载
class LiTS25DDataset(Dataset):
    def __init__(self, preprocess_path):
        """
        加载2.5D预处理数据
        参数:
            preprocess_path: 预处理数据保存路径
        """
        self.preprocess_path = preprocess_path
        self.file_list = [f for f in os.listdir(preprocess_path) if f.endswith('.npy')]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        try:
            # 加载npy文件
            file_path = os.path.join(self.preprocess_path, self.file_list[idx])
            data = np.load(file_path)
            
            # 验证数据形状和大小
            if data.size == 0 or data.shape != (4, 512, 512):
                print(f"警告: 文件 {self.file_list[idx]} 形状异常: {data.shape}，使用替代数据")
                # 如果当前索引有问题，尝试使用另一个有效索引
                alt_idx = (idx + 1) % len(self.file_list)
                return self.__getitem__(alt_idx)
            
            # 拆分输入和标签 (根据您的预处理逻辑)
            vol = data[:3]  # 前3个通道是输入 (3个相邻切片)
            lab = data[3:]  # 最后1个通道是标签 (中间切片)
            
            # 转换为PyTorch张量
            vol = torch.from_numpy(vol).float()
            lab = torch.from_numpy(lab).float()
        except Exception as e:
            print(f"加载文件 {self.file_list[idx]} 时出错: {e}，使用替代数据")
            # 如果发生任何错误，尝试使用另一个索引
            alt_idx = (idx + 1) % len(self.file_list)
            return self.__getitem__(alt_idx)

        return vol, lab

#模型训练
def train_model(model, train_loader, val_loader, num_epochs=20, lr=0.001,
                save_dir="./Liver/results", num_visualize=4, patience=3,
                checkpoint_interval=1, resume=True):
    """
    训练模型并计算评估指标

    参数:
        model: 要训练的模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        num_epochs: 训练轮数
        lr: 学习率
        save_dir: 结果保存目录
        num_visualize: 每个epoch可视化的样本数量
        patience: 早停耐心值
        checkpoint_interval: 断点保存间隔
        resume: 是否从断点恢复训练
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, "predictions"), exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()  # 二值交叉熵损失

    # 添加学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    # 初始化训练状态
    start_epoch = 0
    best_val_loss = float('inf')
    best_val_dice = 0.0
    epochs_no_improve = 0

    # 断点文件路径
    checkpoint_path = os.path.join(save_dir, "checkpoint.pth")

    # 尝试从断点恢复训练
    if resume and os.path.exists(checkpoint_path):
        print(f"从断点恢复训练: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)

        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])

        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        best_val_dice = checkpoint['best_val_dice']
        epochs_no_improve = checkpoint['epochs_no_improve']

        print(f"恢复训练: 从第 {start_epoch} 轮开始")
        print(f"最佳验证损失: {best_val_loss:.4f}, 最佳Dice: {best_val_dice:.4f}")

    # 创建日志文件
    log_path = os.path.join(save_dir, "training_log.csv")
    if not (resume and os.path.exists(log_path)):
        with open(log_path, "w") as f:
            f.write("epoch,train_loss,val_loss,val_dice,val_dsc,val_miou,lr\n")

    current_lr=0.001
    for epoch in range(start_epoch, num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Train"):
            inputs, labels = inputs.to(device), labels.to(device)
            # 前向传播
            outputs = model(inputs)

            # 计算损失
            loss = criterion(outputs, labels)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        train_loss = train_loss / len(train_loader.dataset)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        total_dice = 0.0
        total_dsc = 0.0
        total_miou = 0.0
        vis_inputs, vis_labels, vis_outputs = None, None, None

        with torch.no_grad():
            for i, (inputs, labels) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Val")):
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)

                # 计算评估指标
                dice_score, dsc_score, miou_score = calculate_metrics(outputs, labels)
                total_dice += dice_score * inputs.size(0)
                total_dsc += dsc_score * inputs.size(0)
                total_miou += miou_score * inputs.size(0)

                # 只保留最后一批用于可视化
                if i == len(val_loader) - 2:  # 最后一批
                    vis_inputs = inputs.cpu()
                    vis_labels = labels.cpu()
                    vis_outputs = outputs.cpu()

        # 计算平均指标
        val_loss = val_loss / len(val_loader.dataset)
        val_dice = total_dice / len(val_loader.dataset)
        val_dsc = total_dsc / len(val_loader.dataset)
        val_miou = total_miou / len(val_loader.dataset)

        old_lr = current_lr
        # 更新学习率
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        if current_lr < old_lr:
            print(f"学习率从 {old_lr:.6f} 降低到 {current_lr:.6f}")

        # 打印和保存结果
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Dice: {val_dice:.4f} | "
              f"DSC: {val_dsc:.4f} | "
              f"mIoU: {val_miou:.4f} | "
              f"LR: {current_lr:.6f}")

        # 记录到日志文件
        with open(log_path, "a") as f:
            f.write(f"{epoch+1},{train_loss:.6f},{val_loss:.6f},{val_dice:.6f},{val_dsc:.6f},{val_miou:.6f},{current_lr:.6f}\n")

        # 可视化预测结果
        if vis_inputs is not None:
            visualize_predictions(
                inputs=vis_inputs[-num_visualize:],  # 只取最后几个样本
                labels=vis_labels[-num_visualize:],
                outputs=vis_outputs[-num_visualize:],
                epoch=epoch,
                save_dir=save_dir
            )

        # 早停和最佳模型保存
        if val_loss < best_val_loss or val_dice > best_val_dice:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            if val_dice > best_val_dice:
                best_val_dice = val_dice
            epochs_no_improve = 0

            # 保存最佳模型
            best_model_path = os.path.join(save_dir, "best_model_2d.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"保存最佳模型: {best_model_path} | "
                  f"Val Loss: {val_loss:.4f}, Dice: {val_dice:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"早停触发于第 {epoch+1} 轮")
                # 训练结束前保存最终模型
                final_model_path = os.path.join(save_dir, f"final_model_epoch_{epoch+1}.pth")
                torch.save(model.state_dict(), final_model_path)
                print(f"保存最终模型: {final_model_path}")
                break

        # 保存断点 (每3轮保存一次)
        if (epoch + 1) % checkpoint_interval == 0:
            # 删除旧的断点文件
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)

            # 保存新断点
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'best_val_dice': best_val_dice,
                'epochs_no_improve': epochs_no_improve,
            }, checkpoint_path)

            print(f"保存断点: {checkpoint_path} (第 {epoch+1} 轮)")

    # 训练完成后删除断点文件
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"删除断点文件: {checkpoint_path}")

    print("训练完成!")
    return best_val_loss, best_val_dice

#评估指标
def calculate_metrics(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    计算分割评估指标

    参数:
        predictions: 模型输出 [B, 1, H, W]
        targets: 真实标签 [B, 1, H, W]
        threshold: 二值化阈值
        smooth: 平滑因子避免除零

    返回:
        dice: Dice系数
        dsc: Dice相似系数 (等同于Dice)
        miou: 平均交并比
    """
    # 二值化预测结果
    preds = (predictions > threshold).float()

    # 展平张量
    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)

    # 计算交集和并集
    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = (preds_flat + targets_flat).sum(dim=1)

    # 计算Dice系数 (DSC)
    dice = (2. * intersection + smooth) / (preds_flat.sum(dim=1) + targets_flat.sum(dim=1) + smooth)

    # 计算IoU (交并比)
    iou = (intersection + smooth) / (union - intersection + smooth)

    # 计算平均指标
    mean_dice = dice.mean().item()
    mean_dsc = mean_dice  # Dice
    mean_miou = iou.mean().item()

    return mean_dice, mean_dsc, mean_miou

#可视化
def visualize_predictions(inputs, labels, outputs, epoch, save_dir, threshold=0.5):
    """
    可视化预测结果并在原图上用红色标记肝脏区域

    参数:
        inputs: 输入图像 (形状 [B, 3, H, W])
        labels: 真实标签 (形状 [B, 1, H, W])
        outputs: 模型输出 (形状 [B, 1, H, W])
        epoch: 当前epoch
        save_dir: 保存目录
        threshold: 分割阈值
    """
    # 确保输入是CPU上的张量
    inputs = inputs.cpu()
    labels = labels.cpu()
    outputs = outputs.cpu()

    # 获取中间切片作为显示的基础图像
    # 输入是3个切片: [前一片, 当前片, 后一片]
    base_images = inputs[:, 1, :, :].unsqueeze(1)  # 使用中间切片 [B, 1, H, W]

    # 创建带标记的图像
    marked_images = []

    for i in range(len(inputs)):
        # 获取基础图像 (当前切片)
        base_img = base_images[i][0].numpy()  # [H, W]

        # 归一化到0-255范围
        base_img = (base_img - base_img.min()) / (base_img.max() - base_img.min()) * 255
        base_img = base_img.astype(np.uint8)

        # 转换为RGB图像
        rgb_img = np.stack([base_img, base_img, base_img], axis=-1)

        # 获取预测结果
        pred_mask = (outputs[i][0] > threshold).float().numpy()  # [H, W]

        # 获取真实标签
        true_mask = labels[i][0].numpy()  # [H, W]

        # 在RGB图像上标记预测的肝脏区域为红色
        # 预测区域: 红色 (255, 0, 0)
        # 真实区域: 绿色 (0, 255, 0)
        # 重叠区域: 黄色 (255, 255, 0)

        # 创建标记图像
        marked_img = rgb_img.copy()

        # 标记预测区域 (红色)
        marked_img[pred_mask > 0, 0] = 255  # 红色通道
        marked_img[pred_mask > 0, 1] = 0
        marked_img[pred_mask > 0, 2] = 0

        # 标记真实区域 (绿色)
        marked_img[true_mask > 0, 0] = 0
        marked_img[true_mask > 0, 1] = 255  # 绿色通道
        marked_img[true_mask > 0, 2] = 0

        # 标记重叠区域 (黄色)
        overlap = (pred_mask > 0) & (true_mask > 0)
        marked_img[overlap, 0] = 255  # 红色通道
        marked_img[overlap, 1] = 255  # 绿色通道
        marked_img[overlap, 2] = 0

        # 转换为PIL图像并添加到列表
        marked_images.append(Image.fromarray(marked_img))

    # 保存可视化结果
    plt.figure(figsize=(15, 5))
    plt.suptitle(f"Epoch {epoch+1} Predictions", fontsize=16)

    for i, img in enumerate(marked_images):
        plt.subplot(1, len(marked_images), i+1)
        plt.imshow(img)
        plt.title(f"Sample {i+1}")
        plt.axis('off')

        # 单独保存每个图像
        img.save(os.path.join(save_dir, "predictions", f"epoch_{epoch+1}_sample_{i+1}.png"))

    # 保存整体图像
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch+1}_predictions.png"), dpi=300)
    plt.close()

#测试模型
def test_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    criterion = nn.BCELoss()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Testing"):
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            test_loss += loss.item() * inputs.size(0)

            # 计算Dice系数 (可选)
            # dice = dice_coeff(outputs, labels)

            # 计算准确率
            predicted = (outputs > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.numel()

    test_loss = test_loss / len(test_loader.dataset)
    accuracy = correct / total

    print(f"Test Loss: {test_loss:.4f} | Accuracy: {accuracy:.4f}")

#使用模型预测，仅支持png和nii.gz格式
def predict_tumor(model_path, input_path, output_path, model_type):
    # 根据模型类别初始化模型并加载权重
    if model_type == "CBAMResUNet":
        model = CBAMResUNet(in_channels=3)
    elif model_type == "scSE_UNet2D":
        model = scSE_UNet2D(in_channels=3, out_channels=1)
    else:
        raise ValueError("不支持的模型类别")

    model.load_state_dict(torch.load(model_path))
    model.eval()

    # 判断输入文件类型
    if input_path.endswith('.png'):
        # 处理PNG图像
        input_img = Image.open(input_path).convert('RGB')
        input_tensor = torch.from_numpy(np.array(input_img)).permute(2, 0, 1).float() / 255.0
        input_tensor = input_tensor.unsqueeze(0)  # 添加batch维度

        with torch.no_grad():
            output = model(input_tensor)

        output_img = output.squeeze().numpy()
        output_img = (output_img > 0.5).astype(np.uint8) * 255
        output_img = Image.fromarray(output_img)
        output_img.save(output_path)

    elif input_path.endswith('.nii.gz'):
        # 处理NIfTI文件
        nii_img = nib.load(input_path)
        nii_data = nii_img.get_fdata()

        # 假设输入是3个连续切片组成的3通道输入
        input_tensor = torch.from_numpy(nii_data).float()
        input_tensor = input_tensor.unsqueeze(0)  # 添加batch维度

        with torch.no_grad():
            output = model(input_tensor)

        output_data = output.squeeze().numpy()
        output_data = (output_data > 0.5).astype(np.uint8)

        # 保存为新的NIfTI文件
        new_nii = nib.Nifti1Image(output_data, nii_img.affine, nii_img.header)
        nib.save(new_nii, output_path)

    else:
        print("不支持的文件格式")