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


def load_model(model_name, model_path, Type,in_channels=3, out_channels=1):
    """根据模型名称加载不同的模型"""
    if model_name == "UNet":
        model = UNet()

    elif model_name == "ResUNet":
        model = ResUNet(in_channels=in_channels, out_channels=out_channels)

    elif model_name == "scSE_UNet2D" :
        model = scSE_UNet2D(in_channels=in_channels, out_channels=out_channels)

    elif model_name == "CBAMResUNet" :
        model = CBAMResUNet(in_channels=in_channels)

    else:
        raise ValueError(f"未知的模型名称: {model_name}。支持的模型: 'UNet', 'ResUNet','scSE_UNet2D', 'CBAMResUNet'")

    # 加载权重
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cuda')))
    else:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

    return model

def main1(input_text, output_path,model,choose):
    # 配置参数
    PNG_ID =  input_text # 要预测的病人ID
    MODEL_NAME = model  # UNet和ResUNet可以预测肝脏和肿瘤，scSE_UNet2D新预测肝脏，CBAMResUNet只能预测肿瘤
    TYPE = choose # type = "Liver" 是预测肝脏，type = "Tumor" 是预测肿瘤
    if TYPE == "Liver":
        NPY_PATH = f"F:\\肝脏肿瘤分割\\肝脏肿瘤分割原数据集\\data/Liver_preprocess/{PNG_ID}.npy"  # 预处理数据路径
    elif TYPE == "Tumor":
        NPY_PATH = f"F:\\肝脏肿瘤分割\\肝脏肿瘤分割原数据集\\data/Tumor_preprocess/{PNG_ID}.npy"


    if MODEL_NAME == "MyModel" and TYPE == "Liver":
        MODEL_NAME = "scSE_UNet2D"
    elif MODEL_NAME == "MyModel" and TYPE == "Tumor":
        MODEL_NAME = "CBAMResUNet"
    # 根据模型名称构建路径
    MODEL_PATH = f"F:\\肝脏肿瘤分割\\LiverSeg\\{TYPE}\\results_{MODEL_NAME}\\best_model_2d.pth" # 训练好的模型路径


    # 加载模型
    model = load_model(MODEL_NAME, MODEL_PATH,TYPE)

    # 预测病人
    predict_single_slice(model, NPY_PATH, output_path)

if __name__ == "__main__":
    main1()
