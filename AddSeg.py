import numpy as np
import SimpleITK as sitk

# 读取肝脏分割结果
liver_seg = sitk.ReadImage("Liver/results_scSE_UNet2D/patient_4_prediction/patient_4_label.nii.gz")
liver_array = sitk.GetArrayFromImage(liver_seg)

# 读取肿瘤分割结果
tumor_seg = sitk.ReadImage("Tumor/results_CBAMResUNet/patient_4_prediction/patient_4_label.nii.gz")
tumor_array = sitk.GetArrayFromImage(tumor_seg)

# 创建一个合并后的分割数组
combined_array = np.zeros_like(liver_array)
combined_array[liver_array > 0] = 1  # 肝脏标签为1
combined_array[tumor_array > 0] = 2  # 肿瘤标签为2

# 将合并后的数组转换为 SimpleITK 图像
combined_seg = sitk.GetImageFromArray(combined_array)
combined_seg.CopyInformation(liver_seg)  # 复制元信息

# 保存合并后的分割结果
sitk.WriteImage(combined_seg, "results/patient_4_label.nii.gz", True)