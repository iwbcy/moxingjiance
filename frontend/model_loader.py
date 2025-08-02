import sys
import os
import torch
import torch.nn as nn

# 添加父目录到系统路径，以便能够导入model模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入模型定义
from model.UNet import UNet  # 标准UNet模型
from model.unetpp_light import UNet as UNetppLight  # 轻量级UNet++模型
from model.ResUNet import ResUNet

# 导入肿瘤分割模型
try:
    from Tumor.CBAMResUNet import CBAMResUNet
    print("成功导入肿瘤分割模型 CBAMResUNet")
except ImportError as e:
    print(f"导入肿瘤分割模型时出错: {str(e)}")
    # 如果导入失败，使用占位模型类
    class CBAMResUNet(nn.Module):
        def __init__(self, in_channels=1):
            super(CBAMResUNet, self).__init__()
            self.conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)
            
        def forward(self, x):
            return self.conv(x)

def load_unet_model(model_path, device='cpu'):
    """
    加载UNet模型
    
    参数:
        model_path: 模型权重文件路径
        device: 运行设备 ('cpu' 或 'cuda')
    
    返回:
        加载好权重的模型
    """
    try:
        # 使用UNetppLight模型加载来自results_UNet++_light目录的权重
        if 'UNet++_light' in model_path:
            # 对于轻量级UNet++模型，使用UNetppLight
            model = UNetppLight(n_channels=3, n_classes=1)
            print("Using UNetppLight model for UNet++_light weights")
        else:
            # 对于标准UNet模型，使用原始UNet
            model = UNet()
            print("Using standard UNet model")
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        print(f"成功加载UNet++模型: {model_path}")
        return model
    except Exception as e:
        print(f"加载UNet++模型时出错: {str(e)}")
        raise

def load_resunet_model(model_path, device='cpu'):
    """
    加载ResUNet模型
    
    参数:
        model_path: 模型权重文件路径
        device: 运行设备 ('cpu' 或 'cuda')
    
    返回:
        加载好权重的模型
    """
    try:
        # ResUNet模型接受in_channels=3参数(3通道输入)
        model = ResUNet(in_channels=3, out_channels=1)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        print(f"成功加载ResUNet模型: {model_path}")
        return model
    except Exception as e:
        print(f"加载ResUNet模型时出错: {str(e)}")
        raise

def load_cbamresunet_model(model_path, device='cpu'):
    """
    加载肿瘤分割模型 CBAMResUNet
    
    参数:
        model_path: 模型权重文件路径
        device: 运行设备 ('cpu' 或 'cuda')
    
    返回:
        加载好权重的模型
    """
    try:
        # CBAMResUNet模型接受in_channels=3参数(3通道输入)
        model = CBAMResUNet(in_channels=3)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        print(f"成功加载CBAMResUNet模型: {model_path}")
        return model
    except Exception as e:
        print(f"加载CBAMResUNet模型时出错: {str(e)}")
        raise

# 根据模型类型加载对应的模型
def load_model(model_type, model_path, device='cpu'):
    """
    根据模型类型加载对应的分割模型
    
    参数:
        model_type: 模型类型 ('unet', 'resunet' 或 'cbamresunet')
        model_path: 模型权重文件路径
        device: 运行设备 ('cpu' 或 'cuda')
    
    返回:
        加载好权重的模型
    """
    model_type = model_type.lower()
    if model_type == 'unet' or model_type == 'unetpp':
        return load_unet_model(model_path, device)
    elif model_type == 'resunet':
        return load_resunet_model(model_path, device)
    elif model_type == 'cbamresunet':
        return load_cbamresunet_model(model_path, device)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}，支持的类型有: unet, unetpp, resunet, cbamresunet")
