import os
import numpy as np
import torch
import nibabel as nib
from PIL import Image
import glob
from tqdm import tqdm

from Prediction_Tools import *
from Tumor.CBAMResUNet import CBAMResUNet


# 加载数据集类（与训练代码相同）
class LiTS25DDataset(torch.utils.data.Dataset):
    def __init__(self, preprocess_path):
        self.preprocess_path = preprocess_path
        self.file_list = [f for f in os.listdir(preprocess_path) if f.endswith('.npy')]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        data = np.load(os.path.join(self.preprocess_path, self.file_list[idx]))
        vol = data[:3]
        lab = data[3:]
        return torch.from_numpy(vol).float(), torch.from_numpy(lab).float()

def load_model(model_path, in_channels=3, out_channels=1):
    """加载训练好的模型"""
    # 初始化模型
    model = CBAMResUNet(in_channels=in_channels)

    # 加载权重
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path))
    else:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

    return model

if __name__ == "__main__":
    # 配置参数
    PATIENT_ID = 4  # 要预测的病人ID
    PREPROCESS_PATH = "E:\肝脏肿瘤分割\肝脏肿瘤分割原数据集\data\Tumor_preprocess"  # 预处理数据路径
    MODEL_PATH = "results_CBAMResUNet/best_model_2d.pth"  # 训练好的模型路径
    SAVE_DIR = f"results_CBAMResUNet/patient_{PATIENT_ID}_prediction"  # 结果保存目录

    # 加载模型
    model = load_model(MODEL_PATH)

    # 预测病人
    predict_patient(model, PATIENT_ID, PREPROCESS_PATH, SAVE_DIR)

    # 生成ITK-SNAP可视化指令
    ct_path = os.path.join(SAVE_DIR, f"patient_{PATIENT_ID}_ct.nii.gz")
    pred_path = os.path.join(SAVE_DIR, f"patient_{PATIENT_ID}_pred.nii.gz")
    label_path = os.path.join(SAVE_DIR, f"patient_{PATIENT_ID}_label.nii.gz")

    visualize_in_itk_snap(ct_path, pred_path, label_path)

    # 打印重要路径
    print("\n重要文件路径:")
    print(f"CT 体积: {ct_path}")
    print(f"预测分割: {pred_path}")
    print(f"真实标签: {label_path}")
    print(f"切片可视化: {os.path.join(SAVE_DIR, 'slices')}")