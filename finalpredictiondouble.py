import sys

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

def main2(input_text, output_path,model):
    print(f"Received input text: {input_text}")

    # 配置参数
    NPY_ID = input_text  #"lits-4-391"  # 要预测的病人ID
    MODEL_NAME = model# UNet和ResUNet可以预测肝脏和肿瘤，scSE_UNet2D只能预测肝脏，CBAMResUNet只能预测肿瘤
    NPY_PATH = f"C:/Users/oliver/Desktop/LiverSeg/dataset_split/preprocess/{NPY_ID}.npy"
    SAVE_DIR = output_path


    # 加载模型
    if MODEL_NAME == "ResUNet":
        MODEL_NAME1 = "ResUNet"
        MODEL_PATH1 = f"C:/Users/oliver/Desktop/LiverSeg/Liver/results_{MODEL_NAME1}/best_model_2d.pth"
        MODEL_NAME2 = "ResUNet"
        MODEL_PATH2 = f"C:/Users/oliver/Desktop/LiverSeg/Tumor/results_{MODEL_NAME2}/best_model_2d.pth"
    elif MODEL_NAME == "UNet":
        MODEL_NAME1 = "UNet"
        MODEL_PATH1 = f"C:/Users/oliver/Desktop/LiverSeg/Liver/results_{MODEL_NAME1}/best_model_2d.pth"
        MODEL_NAME2 = "UNet"
        MODEL_PATH2 = f"C:/Users/oliver/Desktop/LiverSeg/Tumor/results_{MODEL_NAME2}/best_model_2d.pth"
    elif MODEL_NAME == "UNet++_light":
        MODEL_NAME1 = "UNet++_light"
        MODEL_PATH1 = f"C:/Users/oliver/Desktop/LiverSeg/Liver/results_{MODEL_NAME1}/best_model_2d.pth"
        MODEL_NAME2 = "UNet++_light"
        MODEL_PATH2 = f"C:/Users/oliver/Desktop/LiverSeg/Tumor/results_{MODEL_NAME2}/best_model_2d.pth"


    model_liver = load_model(MODEL_NAME1, MODEL_PATH1)
    model_tumor = load_model(MODEL_NAME2, MODEL_PATH2)

    predict_double_slice(model_liver, model_tumor, NPY_PATH, SAVE_DIR)

    #生成可视图像
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new('RGB', (400, 200), color=(73, 109, 137))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except:
        font = ImageFont.load_default()
    d.text((10, 10), f"输入文本: {input_text}", fill=(255, 255, 0), font=font)
    d.text((10, 60), "预测结果可视化", fill=(255, 255, 0), font=font)
    # 根据模型名称构建路径
    print(f"预测图片已保存至: {SAVE_DIR}")


def load_model(model_name, model_path, in_channels=3, out_channels=1):
    """根据模型名称加载不同的模型"""
    if model_name == "UNet++_light":
        model = UNet()

    elif model_name == "ResUNet":
        model = ResUNet(in_channels=in_channels, out_channels=out_channels)

    else:
        raise ValueError(f"未知的模型名称: {model_name}。支持的模型: 'UNet', 'ResUNet','scSE_UNet2D', 'CBAMResUNet'")

    # 加载权重
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cuda')))
    else:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

    return model

if __name__ == "__main__":
    main2();