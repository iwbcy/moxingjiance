import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """带有预激活的残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        # 主路径
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 捷径路径（当输入输出维度不匹配时）
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)
        return out

class DownBlock(nn.Module):
    """下采样块 - 包含残差块和下采样"""
    def __init__(self, in_channels, out_channels, dropout_prob=0.0):
        super(DownBlock, self).__init__()
        self.res_block = ResidualBlock(in_channels, out_channels, stride=1)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        x = self.res_block(x)
        x = self.dropout(x)
        return x, self.pool(x)

class UpBlock(nn.Module):
    """上采样块 - 包含上采样和残差块"""
    def __init__(self, in_channels, out_channels):
        super(UpBlock, self).__init__()
        # 上采样层
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, in_channels//2, kernel_size=3, padding=1)
        )

        # 残差块
        self.res_block = ResidualBlock(in_channels, out_channels)

    def forward(self, x, skip):
        # 上采样
        x = self.up(x)

        # 对齐空间维度
        diff_h = skip.shape[2] - x.shape[2]
        diff_w = skip.shape[3] - x.shape[3]

        x = F.pad(x, [diff_w//2, diff_w - diff_w//2,
                      diff_h//2, diff_h - diff_h//2])

        # 拼接特征图
        x = torch.cat([skip, x], dim=1)

        # 通过残差块
        return self.res_block(x)

class ResUNet(nn.Module):
    """残差UNet模型"""
    def __init__(self, in_channels=3, out_channels=1):
        super(ResUNet, self).__init__()

        # 初始卷积层
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        # 编码器路径 (下采样)
        self.down1 = DownBlock(16, 32, dropout_prob=0.1)
        self.down2 = DownBlock(32, 64, dropout_prob=0.1)
        self.down3 = DownBlock(64, 128, dropout_prob=0.2)
        self.down4 = DownBlock(128, 256, dropout_prob=0.2)

        # 瓶颈层
        self.bottleneck = nn.Sequential(
            ResidualBlock(256, 512),
            nn.Dropout2d(0.3)
        )

        # 解码器路径 (上采样)
        self.up1 = UpBlock(512, 256)
        self.up2 = UpBlock(256, 128)
        self.up3 = UpBlock(128, 64)
        self.up4 = UpBlock(64, 32)

        # 最终输出层
        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        # 初始卷积
        x0 = self.initial_conv(x)

        # 编码器路径
        x1, p1 = self.down1(x0)  # 32
        x2, p2 = self.down2(p1)  # 64
        x3, p3 = self.down3(p2)  # 128
        x4, p4 = self.down4(p3)  # 256

        # 瓶颈层
        b = self.bottleneck(p4)  # 512

        # 解码器路径
        d1 = self.up1(b, x4)     # 256
        d2 = self.up2(d1, x3)    # 128
        d3 = self.up3(d2, x2)    # 64
        d4 = self.up4(d3, x1)    # 32

        # 最终输出
        out = self.final_conv(d4)
        return torch.sigmoid(out)