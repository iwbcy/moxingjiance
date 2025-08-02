import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """轻量级双重卷积块，使用更少的参数"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            # 使用1x1卷积降维
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=1),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
            # 使用3x3深度可分离卷积代替标准卷积，减少参数量
            nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, padding=1, groups=out_channels // 2),
            nn.Conv2d(out_channels // 2, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    """轻量级UNet++架构，减少特征通道数和层数"""
    def __init__(self, n_channels=1, n_classes=3):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        
        # 减少初始通道数，从64降至32
        base_channels = 32
        
        # 编码器（下采样路径）- 减少特征通道数
        self.inc = DoubleConv(n_channels, base_channels)
        self.down1 = DoubleConv(base_channels, base_channels * 2)
        self.down2 = DoubleConv(base_channels * 2, base_channels * 4)
        self.down3 = DoubleConv(base_channels * 4, base_channels * 8)
        # 移除最深层，减少一层网络深度
        
        # 解码器（上采样路径）
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up_conv1 = DoubleConv(base_channels * 8 + base_channels * 4, base_channels * 4)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up_conv2 = DoubleConv(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up_conv3 = DoubleConv(base_channels * 2 + base_channels, base_channels)
        
        # 输出层
        self.outc = nn.Conv2d(base_channels, n_classes, kernel_size=1)
        
    def forward(self, x):
        # 下采样路径
        x1 = self.inc(x)
        x2 = self.down1(F.max_pool2d(x1, 2))
        x3 = self.down2(F.max_pool2d(x2, 2))
        x4 = self.down3(F.max_pool2d(x3, 2))
        
        # 上采样路径
        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.up_conv1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.up_conv2(x)
        
        x = self.up3(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up_conv3(x)
        
        # 输出分类结果
        logits = self.outc(x)
        return logits
