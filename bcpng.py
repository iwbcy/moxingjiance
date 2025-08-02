import os
import numpy as np
import nibabel as nib
from PIL import Image
import matplotlib.pyplot as plt

def convert_nii_to_png(nii_path, output_dir, num_slices=None, slice_indices=None, window_level=40, window_width=400):
    """
    将NIfTI文件中的CT切片转换为PNG图像

    参数:
        nii_path: NIfTI文件路径
        output_dir: PNG保存目录
        num_slices: 要转换的切片数量（随机选择）
        slice_indices: 指定要转换的切片索引列表
        window_level: 窗位（用于CT值转换）
        window_width: 窗宽（用于CT值转换）
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载NIfTI文件
    nii_img = nib.load(nii_path)
    ct_data = nii_img.get_fdata()

    # 获取文件基本信息
    filename = os.path.basename(nii_path).replace('.nii', '')
    depth = ct_data.shape[2]

    print(f"文件: {filename}")
    print(f"体积尺寸: {ct_data.shape}")
    print(f"切片数量: {depth}")

    # 确定要转换的切片索引
    if slice_indices:
        indices = slice_indices
    elif num_slices:
        # 随机选择指定数量的切片
        indices = np.random.choice(range(depth), min(num_slices, depth), replace=False)
        indices.sort()
    else:
        # 默认转换所有切片
        indices = range(depth)

    print(f"将转换 {len(indices)} 张切片")

    # 转换并保存切片
    for i in indices:
        # 获取当前切片
        slice_data = ct_data[:, :, i]

        # 应用窗宽窗位
        min_val = window_level - window_width / 2
        max_val = window_level + window_width / 2

        # 限制CT值范围
        slice_data = np.clip(slice_data, min_val, max_val)

        # 旋转图像使其方向正确（根据NIfTI方向）
        rotated = np.rot90(slice_data, k=1)

        # 创建并保存图像
        img = Image.fromarray(rotated)
        save_path = os.path.join(output_dir, f"{filename}_slice_{i:03d}.png")
        img.save(save_path)

        print(f"已保存: {save_path}")

    # 显示最后一幅转换后的图像（用于预览）
    plt.figure(figsize=(10, 10))
    plt.imshow(rotated, cmap='gray')
    plt.title(f"Slice {i} of {filename}")
    plt.axis('off')

    # 保存预览图
    preview_path = os.path.join(output_dir, f"{filename}_preview.png")
    plt.savefig(preview_path, bbox_inches='tight', pad_inches=0)
    plt.close()

    print(f"预览图已保存至: {preview_path}")
    print("转换完成!")

if __name__ == "__main__":
    # 配置参数
    NII_PATH = r"E:\肝脏肿瘤分割\肝脏肿瘤分割原数据集\data\volume\volume-4.nii"
    OUTPUT_DIR = r"converted_pngs"

    # 转换选项（二选一）:
    # 1. 转换所有切片
    # convert_nii_to_png(NII_PATH, OUTPUT_DIR)

    # 2. 随机转换20张切片
    # convert_nii_to_png(NII_PATH, OUTPUT_DIR, num_slices=20)

    # 3. 转换指定索引的切片（例如中间附近的切片）
    convert_nii_to_png(NII_PATH, OUTPUT_DIR, slice_indices=[350, 360, 370, 380, 390, 400, 410, 420, 430, 440])