
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class DoubleConv(nn.Module):
    """两次卷积：Conv + BN + ReLU"""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.double_conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UpBlock(nn.Module):
    """上采样 + 跳跃连接 + 双卷积"""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels
        )

        self.eca_attention = ECABlock()

    def forward(self, x, skip=None, output_size=None):

        if skip is not None:
            target_size = skip.shape[2:]
        else:
            target_size = output_size

        x = F.interpolate(
            x,
            size=target_size,
            mode='bilinear',
            align_corners=False
        )

        if skip is not None:
            x = torch.cat([x, skip], dim=1)
            x = self.eca_attention(x)

        return self.conv(x)


class UNet(nn.Module):
    """
    Swin-Tiny + U-Net

    输入：
        [B, 3, H, W]

    输出：
        [B, n_classes, H, W]
    """

    def __init__(
        self,
        n_channels=3,
        n_classes=2,
        pretrained=True,
        freeze_encoder=False
    ):
        super().__init__()

        self.n_channels = n_channels
        self.n_classes = n_classes

        self.cnn_branch = ShallowCNN(
            in_channels=3,
            out_channels=64
        )

        self.eca_attention = ECABlock()

        self.cnn_decode_fusion = nn.Sequential(
            nn.Conv2d(
                128, 64,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                64, 64,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 1. Swin-Tiny 编码器
        self.encoder = timm.create_model(
            'swin_tiny_patch4_window7_224.ms_in1k',
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3)
        )

        # Swin-Tiny 四级特征通道数
        # 56×56×96
        # 28×28×192
        # 14×14×384
        # 7×7×768

        # 2. U-Net 解码器

        # 7 -> 14，融合 Stage 3
        self.up1 = UpBlock(
            in_channels=768,
            skip_channels=384,
            out_channels=384
        )

        # 14 -> 28，融合 Stage 2
        self.up2 = UpBlock(
            in_channels=384,
            skip_channels=192,
            out_channels=192
        )

        # 28 -> 56，融合 Stage 1
        self.up3 = UpBlock(
            in_channels=192,
            skip_channels=96,
            out_channels=96
        )

        # 56 -> 112，无跳跃连接
        self.up4 = UpBlock(
            in_channels=96,
            skip_channels=0,
            out_channels=64
        )

        # 112 -> 224，无跳跃连接
        self.up5 = UpBlock(
            in_channels=64,
            skip_channels=0,
            out_channels=32
        )

        # 3. 分割预测头
        self.outc = nn.Conv2d(
            32,
            n_classes,
            kernel_size=1
        )

        # 4. 是否冻结编码器
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def _to_nchw(self, feature, channels):
        """
        兼容不同 timm 版本的特征输出格式：
        NCHW 或 NHWC。
        """

        if feature.shape[1] == channels:
            return feature

        if feature.shape[-1] == channels:
            return feature.permute(0, 3, 1, 2).contiguous()

        raise RuntimeError(
            f"无法识别特征图格式: {feature.shape}"
        )

    def forward(self, x):

        input_size = x.shape[2:]

        # cnn分支输出112*112的浅层高分辨率特征
        cnn_feature = self.cnn_branch(x)

        # 1. Swin 编码器提取多尺度特征
        features = self.encoder(x)



        f1 = self._to_nchw(features[0], 96)
        f2 = self._to_nchw(features[1], 192)
        f3 = self._to_nchw(features[2], 384)
        f4 = self._to_nchw(features[3], 768)

        # 2. U-Net 解码
        x = self.up1(f4, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)

        x = self.up4(
            x,
            output_size=(input_size[0] // 2, input_size[1] // 2)
        )

        # CNN 特征与解码器特征融合
        x = torch.cat([x, cnn_feature], dim=1)
        x = self.eca_attention(x)

        x = self.cnn_decode_fusion(x)

        x = self.up5(
            x,
            output_size=input_size
        )

        # 3. 输出分割结果
        logits = self.outc(x)

        return logits



import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    """普通卷积 + BN + ReLU"""

    def __init__(self, in_channels, out_channels,
                 kernel_size=3, stride=1):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""

    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        self.block = nn.Sequential(

            # Depthwise Conv
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            # Pointwise Conv
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ShallowCNN(nn.Module):
    """
    轻量 CNN 浅层特征提取分支

    Input:
        [B, 3, 224, 224]

    Output:
        [B, 64, 112, 112]
    """

    def __init__(self, in_channels=3, out_channels=64):

        super().__init__()

        self.stem = ConvBNReLU(
            in_channels,
            32,
            kernel_size=3,
            stride=1
        )

        self.detail_conv = DepthwiseSeparableConv(
            32,
            32,
            stride=1
        )

        self.downsample = DepthwiseSeparableConv(
            32,
            out_channels,
            stride=2
        )

    def forward(self, x):

        x = self.stem(x)
        x = self.detail_conv(x)
        x = self.downsample(x)

        return x

class ECABlock(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.conv = nn.Conv1d(
            1, 1,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)

        y = self.conv(y)

        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)

        return x * y


if __name__ == '__main__':

    model = ShallowCNN(
        in_channels=3,
        out_channels=64
    )

    x = torch.randn(1, 3, 224, 224)

    y = model(x)

    print("输入尺寸:", x.shape)
    print("输出尺寸:", y.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("参数量:", total_params)
