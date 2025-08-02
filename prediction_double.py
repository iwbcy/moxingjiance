from Prediction_Tools import *
import os
import torch

from Liver.scSE_UNet2D import scSE_UNet2D
from Tumor.CBAMResUNet import CBAMResUNet
from model.ResUNet import ResUNet
from model.UNet import UNet


# 加载数据集类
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


def load_model(model_name, model_path, in_channels=3, out_channels=1):
    """根据模型名称加载不同的模型"""
    if model_name == "UNet":
        model = UNet()

    elif model_name == "ResUNet":
        model = ResUNet(in_channels=in_channels, out_channels=out_channels)

    elif model_name == "scSE_UNet2D":
        model = scSE_UNet2D(in_channels=in_channels, out_channels=out_channels)

    elif model_name == "CBAMResUNet":
        model = CBAMResUNet(in_channels=in_channels)

    else:
        raise ValueError(f"未知的模型名称: {model_name}。支持的模型: 'UNet', 'ResUNet','scSE_UNet2D', 'CBAMResUNet'")

    # 加载权重
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cuda')))
    else:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

    return model

if __name__ == "__main__":
    # 配置参数
    NPY_ID = "lits-4-391"  # 要预测的病人ID
    MODEL_NAME = "ResUNet"# UNet和ResUNet可以预测肝脏和肿瘤，scSE_UNet2D只能预测肝脏，CBAMResUNet只能预测肿瘤
    NPY_PATH = f"F:\肝脏肿瘤分割\肝脏肿瘤分割原数据集\data\Tumor_preprocess\{NPY_ID}.npy"


    # 根据模型名称构建路径
    SAVE_DIR = f"seg_final/results_{MODEL_NAME}/{NPY_ID}_prediction"  # 结果保存目录


    # 加载模型
    if MODEL_NAME == "ResUNet":
        MODEL_NAME1 = "ResUNet"
        MODEL_PATH1 = f"Liver/results_{MODEL_NAME1}/best_model_2d.pth"
        MODEL_NAME2 = "ResUNet"
        MODEL_PATH2 = f"Tumor/results_{MODEL_NAME2}/best_model_2d.pth"
    elif MODEL_NAME == "UNet":
        MODEL_NAME1 = "UNet"
        MODEL_PATH1 = f"Liver/results_{MODEL_NAME1}/best_model_2d.pth"
        MODEL_NAME2 = "UNet"
        MODEL_PATH2 = f"Tumor/results_{MODEL_NAME2}/best_model_2d.pth"
    elif MODEL_NAME == "MyModel":
        MODEL_NAME1 = "scSE_UNet2D"
        MODEL_PATH1 = f"Liver/results_{MODEL_NAME1}/best_model_2d.pth"
        MODEL_NAME2 = "CBAMResUNet"
        MODEL_PATH2 = f"Tumor/results_{MODEL_NAME2}/best_model_2d.pth"


    model_liver = load_model(MODEL_NAME1, MODEL_PATH1)
    model_tumor = load_model(MODEL_NAME2, MODEL_PATH2)

    # 预测病人
    predict_double_slice(model_liver, model_tumor, NPY_PATH, SAVE_DIR)
