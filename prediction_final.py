from Prediction_Tools import *
import os
import torch
from model.ResUNet import ResUNet
from model.UNet import UNet
from model.unetpp_light import UNet as UNetppLight  # 导入轻量级UNet++模型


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
    if model_name == "UNet" or model_name == "UNetpp":  # 添加对UNetpp的支持
        # 检查是否使用UNet++_light模型
        if "UNet++_light" in model_path:
            print(f"使用UNetppLight模型加载{model_path}")
            model = UNetppLight(n_channels=in_channels, n_classes=out_channels)
        else:
            print(f"使用标准UNet模型加载{model_path}")
            model = UNet()

    elif model_name == "ResUNet":
        model = ResUNet(in_channels=in_channels, out_channels=out_channels)

    else:
        raise ValueError(f"未知的模型名称: {model_name}。支持的模型: 'UNet', 'UNetpp', 'ResUNet'")

    # 加载权重
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cuda')))
    else:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

    return model

if __name__ == "__main__":
    # 配置参数
    PATIENT_ID = 4  # 要预测的病人ID
    MODEL_NAME = "ResUNet"  # UNet和ResUNet可以预测肝脏和肿瘤，scSE_UNet2D新预测肝脏，CBAMResUNet只能预测肿瘤
    TYPE = "Tumor" # type = "Liver" 是预测肝脏，type = "Tumor" 是预测肿瘤
    if TYPE == "Liver":
        PREPROCESS_PATH = "C:/Users/oliver/Desktop/LiverSeg/dataset_split/preprocess"  # 预处理数据路径
    elif TYPE == "Tumor":
        PREPROCESS_PATH = "C:/Users/oliver/Desktop/LiverSeg/dataset_split/preprocess"



    # 根据模型名称构建路径
    RESULTS_DIR = f"results/results_{TYPE}_{MODEL_NAME}"
    MODEL_PATH = f"{TYPE}/results_{MODEL_NAME}/best_model_2d.pth" # 训练好的模型路径
    SAVE_DIR = os.path.join(RESULTS_DIR, f"patient_{PATIENT_ID}_prediction")  # 结果保存目录

    # 确保目录存在
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 加载模型
    model = load_model(MODEL_NAME, MODEL_PATH)

    # 预测病人
    predict_patient(model, PATIENT_ID, PREPROCESS_PATH, SAVE_DIR)

    # 生成ITK-SNAP可视化指令
    ct_path = os.path.join(SAVE_DIR, f"patient_{PATIENT_ID}_ct.nii.gz")
    pred_path = os.path.join(SAVE_DIR, f"patient_{PATIENT_ID}_pred.nii.gz")
    label_path = os.path.join(SAVE_DIR, f"patient_{PATIENT_ID}_label.nii.gz")


    # 打印重要路径
    print("\n重要文件路径:")
    print(f"模型名称: {MODEL_NAME}")
    print(f"结果目录: {RESULTS_DIR}")
    print(f"CT 体积: {ct_path}")
    print(f"预测分割: {pred_path}")
    print(f"真实标签: {label_path}")
    print(f"切片可视化: {os.path.join(SAVE_DIR, 'slices')}")