import os
import re

import numpy as np
import torch
import nibabel as nib
from PIL import Image
import glob

from matplotlib import pyplot as plt
from tqdm import tqdm


#下面三个是单独预测肝脏或肿瘤的，预测所以文件名带有patient_id的npy文件
def predict_patient(model, patient_id, preprocess_path, save_dir, device="cuda"):
    """
    预测特定病人的所有切片并保存结果

    参数:
        model: 训练好的模型
        patient_id: 病人ID (如2)
        preprocess_path: 预处理数据路径
        save_dir: 结果保存目录
        device: 计算设备
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, "slices"), exist_ok=True)

    # 获取该病人的所有预处理文件
    preprocess_path1="E:\肝脏肿瘤分割\肝脏肿瘤分割原数据集\data\Liver_preprocess"
    pattern = os.path.join(preprocess_path, f"lits-{patient_id}-*.npy")
    patient_files = sorted(glob.glob(pattern))

    #计算肿瘤比肝脏少了几张图片
    pattern1 = os.path.join(preprocess_path1, f"lits-{patient_id}-*.npy")
    patient_files1 = sorted(glob.glob(pattern1))
    numbers = [
        int(os.path.basename(f).replace('.npy', '').split('-')[-1])
        for f in patient_files
    ]
    numbers1 = [
        int(os.path.basename(f).replace('.npy', '').split('-')[-1])
        for f in patient_files1
    ]
    print(f"范围: {min(numbers)} - {max(numbers)}")
    print(f"范围: {min(numbers1)} - {max(numbers1)}")
    head = min(numbers)-min(numbers1)
    last = max(numbers1)-max(numbers)

    # 初始化存储数组
    ct_volume = []
    pred_volume = []
    label_volume = []

    model.eval()
    model.to(device)

    # 提取切片索引并排序
    slice_indices = []
    for file in patient_files:
        # 假设文件名格式为 lits-{patient_id}-{slice_index}.npy
        match = re.search(rf"lits-{patient_id}-(\d+).npy", os.path.basename(file))
        slice_indices.append(int(match.group(1)))

    # 按切片索引排序文件
    sorted_files = [file for _, file in sorted(zip(slice_indices, patient_files))]
    # 逐个切片进行预测
    i = 1
    for file_path in tqdm(sorted_files, desc=f"预测病人 {patient_id}"):
        # 加载数据
        data = np.load(file_path)
        vol = data[:3]  # [3, H, W]
        lab = data[3:]  # [1, H, W]

        # 转换为张量并添加批次维度
        input_tensor = torch.from_numpy(vol).float().unsqueeze(0).to(device)

        # 预测
        with torch.no_grad():
            output = model(input_tensor)
            pred = (output.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)

        # 获取中间切片作为基础图像
        base_slice = vol[1]  # 中间切片
        # 保存到体积数组
        ct_volume.append(base_slice)
        pred_volume.append(pred.squeeze(0))
        label_volume.append(lab.squeeze(0))

        # 可视化当前切片
        visualize_slice(base_slice, lab.squeeze(0), pred.squeeze(0), file_path, save_dir)
        i = i+1

    # 转换为3D数组
    ct_volume = np.array(ct_volume)
    pred_volume = np.array(pred_volume)
    label_volume = np.array(label_volume)
    #保证切片数量一致
    zero_slice = np.zeros_like(pred_volume[0])
    if(head>0):
        pred_volume = np.concatenate((
            np.array([zero_slice] * head),
            pred_volume
        ), axis=0)
        label_volume = np.concatenate((
            np.array([zero_slice] * head),
            label_volume
        ), axis=0)

    if(last>0):
        pred_volume = np.concatenate((
            pred_volume,
            np.array([zero_slice] * last)
        ), axis=0)
        label_volume = np.concatenate((
            label_volume,
            np.array([zero_slice] * last)
        ), axis=0)



    # 保存为NIFTI文件用于ITK-SNAP
    save_nifti(ct_volume, os.path.join(save_dir, f"patient_{patient_id}_ct.nii.gz"))
    save_nifti(pred_volume, os.path.join(save_dir, f"patient_{patient_id}_pred.nii.gz"))
    save_nifti(label_volume, os.path.join(save_dir, f"patient_{patient_id}_label.nii.gz"))

def visualize_slice(ct_slice, label_slice, pred_slice, file_path, save_dir):
    """可视化单个切片并保存结果"""
    # 创建RGB图像用于可视化
    filename = os.path.basename(file_path).replace(".npy", ".png")
    save_path = os.path.join(save_dir, "slices", filename)

    # 归一化CT切片
    ct_normalized = (ct_slice - ct_slice.min()) / (ct_slice.max() - ct_slice.min())
    ct_rgb = np.stack([ct_normalized] * 3, axis=-1) * 255

    # 创建标记图像
    marked_img = ct_rgb.copy().astype(np.uint8)

    # 标记预测区域 (红色)
    marked_img[pred_slice > 0, 0] = 255  # 红色通道
    marked_img[pred_slice > 0, 1] = 0
    marked_img[pred_slice > 0, 2] = 0

    # 标记真实区域 (绿色)
    marked_img[label_slice > 0, 0] = 0
    marked_img[label_slice > 0, 1] = 255  # 绿色通道
    marked_img[label_slice > 0, 2] = 0

    # 标记重叠区域 (黄色)
    overlap = (pred_slice > 0) & (label_slice > 0)
    marked_img[overlap, 0] = 255  # 红色通道
    marked_img[overlap, 1] = 255  # 绿色通道
    marked_img[overlap, 2] = 0

    # 保存图像
    Image.fromarray(marked_img).save(save_path)

def save_nifti(data, file_path):
    """将3D数组保存为NIFTI格式 (使用nibabel)"""
    # 创建NIFTI图像
    affine = np.eye(4)  # 使用单位矩阵作为仿射变换
    img = nib.Nifti1Image(data.astype(np.float32), affine)

    # 保存文件
    nib.save(img, file_path)

#下面两个是单独预测肝脏或肿瘤的，只预测一个npy文件
def predict_single_slice(model, npy_path, save_path, device="cuda"):
    """
    预测单个切片并保存可视化结果

    参数:
        model: 训练好的模型
        npy_path: 单个切片.npy文件路径
        save_path: 结果保存路径 (PNG格式)
        device: 计算设备
    """
    # 加载数据
    data = np.load(npy_path)
    vol = data[:3]  # [3, H, W] 输入图像
    lab = data[3:] if len(data) > 3 else None  # [1, H, W] 标签 (如果有)

    # 转换为张量并添加批次维度
    input_tensor = torch.from_numpy(vol).float().unsqueeze(0).to(device)

    # 预测
    model.eval()
    model.to(device)
    with torch.no_grad():
        output = model(input_tensor)
        pred = (output.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)

    # 获取中间切片作为基础图像
    base_slice = vol[1]  # 中间切片

    # 可视化并保存结果
    visualize_single_slice(base_slice, pred.squeeze(0), lab.squeeze(0) if lab is not None else None, save_path)

def visualize_single_slice(ct_slice, pred_slice, label_slice, save_path):
    """可视化单个切片并保存结果"""
    # 打印输入数据的形状和范围，便于调试
    print(f"visualize_single_slice - CT切片形状: {ct_slice.shape}")
    print(f"visualize_single_slice - CT切片范围: {ct_slice.min():.4f} - {ct_slice.max():.4f}")
    print(f"visualize_single_slice - 预测切片形状: {pred_slice.shape}")
    print(f"visualize_single_slice - 预测切片唯一值: {np.unique(pred_slice)}")
    if label_slice is not None:
        print(f"visualize_single_slice - 标签切片形状: {label_slice.shape}")
        print(f"visualize_single_slice - 标签切片唯一值: {np.unique(label_slice)}")
    
    # 归一化CT切片
    ct_normalized = (ct_slice - ct_slice.min()) / (ct_slice.max() - ct_slice.min())
    ct_rgb = np.stack([ct_normalized] * 3, axis=-1) * 255

    # 创建标记图像 - 使用原始完整切片
    marked_img = ct_rgb.copy().astype(np.uint8)

    # 标记预测区域 (红色)
    marked_img[pred_slice > 0, 0] = 255  # 红色通道
    marked_img[pred_slice > 0, 1] = 0
    marked_img[pred_slice > 0, 2] = 0

    # 如果有标签，标记真实区域和重叠区域
    if label_slice is not None:
        # 标记真实区域 (绿色)
        marked_img[label_slice > 0, 0] = 0
        marked_img[label_slice > 0, 1] = 255  # 绿色通道
        marked_img[label_slice > 0, 2] = 0

        # 标记重叠区域 (黄色)
        overlap = (pred_slice > 0) & (label_slice > 0)
        marked_img[overlap, 0] = 255  # 红色通道
        marked_img[overlap, 1] = 255  # 绿色通道
        marked_img[overlap, 2] = 0

    # 创建可视化图像
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # 显示原始CT图像
    ax[0].imshow(ct_slice, cmap='gray')
    ax[0].set_title('Original CT Slice')
    ax[0].axis('off')

    # 显示标记后的图像
    ax[1].imshow(marked_img)
    title = 'Prediction (Red)'
    if label_slice is not None:
        title += ' vs Label (Green)'
    ax[1].set_title(title)
    ax[1].axis('off')

    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()

    # 同时保存纯标记图像
    pure_save_path = os.path.splitext(save_path)[0] + '_pure.png'
    Image.fromarray(marked_img).save(pure_save_path)

#下面两个是肝脏肿瘤结合到一起的，只预测一个npy文件
def predict_double_slice(model_liver, model_tumor, npy_path, save_path, device="cuda"):
    """
    预测单个切片并保存可视化结果（双模型版本）

    参数:
        model_liver: 肝脏分割模型
        model_tumor: 肿瘤分割模型
        npy_path: 单个切片.npy文件路径
        save_path: 结果保存路径 (PNG格式)
        device: 计算设备
    """
    # 加载数据
    data = np.load(npy_path)
    vol = data[:3]  # [3, H, W] 输入图像
    lab = data[3:] if len(data) > 3 else None  # [1, H, W] 标签 (如果有)

    # 转换为张量并添加批次维度
    input_tensor = torch.from_numpy(vol).float().unsqueeze(0).to(device)

    # 肝脏分割预测
    model_liver.eval()
    model_liver.to(device)
    with torch.no_grad():
        output_liver = model_liver(input_tensor)
        pred_liver = (output_liver.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)

    # 肿瘤分割预测
    model_tumor.eval()
    model_tumor.to(device)
    with torch.no_grad():
        output_tumor = model_tumor(input_tensor)
        pred_tumor = (output_tumor.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)

    # 获取中间切片作为基础图像
    base_slice = vol[1]  # 中间切片

    # 可视化并保存结果
    visualize_double_slice(base_slice, pred_liver.squeeze(0), pred_tumor.squeeze(0),
                         lab.squeeze(0) if lab is not None else None, save_path)

def visualize_double_slice(ct_slice, pred_liver, pred_tumor, label_slice, save_path):
    """可视化单个切片并保存结果（双模型版本）"""
    # 归一化CT切片
    ct_normalized = (ct_slice - ct_slice.min()) / (ct_slice.max() - ct_slice.min())
    ct_rgb = np.stack([ct_normalized] * 3, axis=-1) * 255

    # 创建标记图像
    marked_img = ct_rgb.copy().astype(np.uint8)

    # 标记肝脏区域 (红色)
    marked_img[pred_liver > 0, 0] = 255  # 红色通道
    marked_img[pred_liver > 0, 1] = 0
    marked_img[pred_liver > 0, 2] = 0

    # 标记肿瘤区域 (绿色)
    marked_img[pred_tumor > 0, 0] = 0
    marked_img[pred_tumor > 0, 1] = 255  # 绿色通道
    marked_img[pred_tumor > 0, 2] = 0

    # 如果有标签，标记真实区域
    # if label_slice is not None:
    #     # 标记真实肝脏区域 (蓝色)
    #     liver_label = (label_slice == 1) | (label_slice == 2)  # LiTS标签中1=肝脏，2=肿瘤
    #     marked_img[liver_label > 0, 0] = 0
    #     marked_img[liver_label > 0, 1] = 0
    #     marked_img[liver_label > 0, 2] = 255  # 蓝色通道
    #
    #     # 标记真实肿瘤区域 (黄色)
    #     tumor_label = (label_slice == 2)
    #     marked_img[tumor_label > 0, 0] = 255  # 红色通道
    #     marked_img[tumor_label > 0, 1] = 255  # 绿色通道
    #     marked_img[tumor_label > 0, 2] = 0

    # 创建可视化图像
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # 显示原始CT图像
    ax[0].imshow(ct_slice, cmap='gray')
    ax[0].set_title('Original CT Slice')
    ax[0].axis('off')

    # 显示标记后的图像
    ax[1].imshow(marked_img)
    title = 'Liver (Red) & Tumor (Green)'
    if label_slice is not None:
        title += '\nLabel: Liver (Blue), Tumor (Yellow)'
    ax[1].set_title(title)
    ax[1].axis('off')

    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()

    # 同时保存纯标记图像
    pure_save_path = os.path.splitext(save_path)[0] + '_pure.png'
    Image.fromarray(marked_img).save(pure_save_path)