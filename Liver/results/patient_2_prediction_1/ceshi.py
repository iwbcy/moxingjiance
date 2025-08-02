import nibabel as nib
import numpy as np

def check_labels_in_nii(file_path):
    # 加载NIfTI文件
    nii_img = nib.load(file_path)
    # 获取数据
    data = nii_img.get_fdata()

    # 获取唯一的标签值
    unique_labels = np.unique(data)

    # 统计每个标签的出现次数
    label_counts = {}
    for label in unique_labels:
        label_counts[label] = np.sum(data == label)

    return unique_labels, label_counts

# 示例使用
nii_file = "patient_2_label.nii.gz"  # 替换为你的文件路径
labels, counts = check_labels_in_nii(nii_file)

print("标签值:", labels)
print("每个标签的出现次数:", counts)