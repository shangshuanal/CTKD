import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
class DoubleConv(nn.Module):
    """(卷积 => BatchNorm => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True), nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """下采样：最大池化 + 双卷积"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """上采样"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class TeacherUNet(nn.Module):
    """Teacher模型：原始UNet"""

    def __init__(self, n_channels=1, n_classes=1, bilinear=True):
        super(TeacherUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return torch.sigmoid(logits)

class StudentUNet_VeryLight(nn.Module):
    """
    Student模型：极轻量化UNet
    通道维度减少到1/4：64 -> 16, 128 -> 32, 256 -> 64, 512 -> 128, 1024 -> 256
    """

    def __init__(self, n_channels=1, n_classes=1, bilinear=True):
        super(StudentUNet_VeryLight, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.inc = DoubleConv(n_channels, 16)
        self.down1 = Down(16, 32)
        self.down2 = Down(32, 64)
        self.down3 = Down(64, 128)
        factor = 2 if bilinear else 1
        self.down4 = Down(128, 256 // factor)
        self.up1 = Up(256, 128 // factor, bilinear)
        self.up2 = Up(128, 64 // factor, bilinear)
        self.up3 = Up(64, 32 // factor, bilinear)
        self.up4 = Up(32, 16, bilinear)
        self.outc = OutConv(16, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return torch.sigmoid(logits)

class CTKDDiscriminator(nn.Module):
    """
    CTKD判别器：用于评估学生输出中哪些区域偏向"fake"
    输出概率D(x_s) ∈ [0,1]，越低表示对应区域越偏向"fake"
    """

    def __init__(self, in_channels=1, base_channels=32):
        super(CTKDDiscriminator, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, stride=2)
        self.bn2 = nn.BatchNorm2d(base_channels * 2)
        self.conv3 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1, stride=2)
        self.bn3 = nn.BatchNorm2d(base_channels * 4)
        self.conv4 = nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=3, padding=1, stride=2)
        self.bn4 = nn.BatchNorm2d(base_channels * 8)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv5 = nn.Conv2d(base_channels * 8, base_channels * 4, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(base_channels * 4)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv6 = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(base_channels * 2)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv7 = nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(base_channels)
        self.conv_out = nn.Conv2d(base_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.relu(self.bn1(self.conv1(x)))
        x2 = self.relu(self.bn2(self.conv2(x1)))
        x3 = self.relu(self.bn3(self.conv3(x2)))
        x4 = self.relu(self.bn4(self.conv4(x3)))
        x5 = self.relu(self.bn5(self.conv5(self.up1(x4))))
        x6 = self.relu(self.bn6(self.conv6(self.up2(x5))))
        x7 = self.relu(self.bn7(self.conv7(self.up3(x6))))
        out = self.sigmoid(self.conv_out(x7))
        return out

class CTKDFusion:
    """
    CTKD融合机制：基于判别器输出将GT信息注入学生输出
    参考PDF文档中的残差加权融合方法
    """

    def __init__(self, sigma=1.0, delta=0.2, use_gaussian_blur=True):
        """
        初始化CTKD融合参数
        
        Args:
            sigma: 高斯平滑的标准差，控制平滑程度
            delta: 残差限制阈值，防止HU值突变
            use_gaussian_blur: 是否使用高斯平滑
        """
        self.sigma = sigma
        self.delta = delta
        self.use_gaussian_blur = use_gaussian_blur

    def smooth_weight(self, weight_map):
        """
        对权重图进行平滑处理，避免局部不连续
        
        Args:
            weight_map: 原始权重图，形状为(batch_size, 1, H, W)
        
        Returns:
            smoothed_weights: 平滑后的权重图
        """
        if not self.use_gaussian_blur or self.sigma <= 0:
            return weight_map

        def create_gaussian_kernel(kernel_size, sigma, device=None):
            """创建高斯核"""
            x = torch.arange(kernel_size, dtype=torch.float32, device=device) - (kernel_size - 1) / 2
            gauss = torch.exp(-x ** 2 / (2 * sigma ** 2))
            gauss = gauss / gauss.sum()
            return gauss

        def apply_gaussian_blur_2d(input_tensor, kernel_size, sigma):
            """应用2D高斯模糊"""
            device = input_tensor.device
            gauss_kernel_1d = create_gaussian_kernel(kernel_size, sigma, device=device)
            gauss_kernel_1d = gauss_kernel_1d.view(1, 1, -1, 1)
            gauss_kernel_1d_t = gauss_kernel_1d.transpose(2, 3)
            padding = kernel_size // 2
            blurred = F.conv2d(input_tensor, gauss_kernel_1d, padding=(padding, 0))
            blurred = F.conv2d(blurred, gauss_kernel_1d_t, padding=(0, padding))
            return blurred
        kernel_size = int(2 * np.ceil(2 * self.sigma) + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        smoothed = apply_gaussian_blur_2d(weight_map, kernel_size, self.sigma)
        return smoothed

    def fuse(self, x_s, x_t, D_xs):
        """
        CTKD融合：将Ground Truth按判别器概率注入学生输出
        
        Args:
            x_s: 学生模型输出
            x_t: Ground Truth（真实标签）
            D_xs: 判别器对学生输出的评估概率，越低表示越偏向"fake"
        
        Returns:
            x_fused: 融合后的重建输出
            weight_map: 融合权重图
        """
        weight_map = 1.0 - D_xs
        weight_map = self.smooth_weight(weight_map)
        if self.delta > 0:
            residual = x_t - x_s
            residual_clipped = torch.clamp(residual, -self.delta, self.delta)
        else:
            residual_clipped = x_t - x_s
        x_fused = x_s + weight_map * residual_clipped
        x_fused = torch.clamp(x_fused, 0.0, 1.0)
        return (x_fused, weight_map)

class StudentUNet_VeryLight4(nn.Module):
    """VeryLight student with one fewer U-Net level (4 levels; teacher has 5)."""

    def __init__(self, n_channels=1, n_classes=1, bilinear=True):
        super(StudentUNet_VeryLight4, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.inc = DoubleConv(n_channels, 16)
        self.down1 = Down(16, 32)
        self.down2 = Down(32, 64)
        self.down3 = Down(64, 128)
        self.up1 = Up(192, 64, bilinear)
        self.up2 = Up(96, 32, bilinear)
        self.up3 = Up(48, 16, bilinear)
        self.outc = OutConv(16, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        z = self.up1(x4, x3)
        z = self.up2(z, x2)
        z = self.up3(z, x1)
        return torch.sigmoid(self.outc(z))