
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from nets.mobilenetv2 import MobileNetV2Backbone
from nets.resnet_model import ResNet18Encoder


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

        # 1. Swin-Tiny 编码器
        self.encoder = timm.create_model(
            'swin_tiny_patch4_window7_224.ms_in1k',
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3)
        )

        # ResNet18 编码器
        self.resnet_encoder = ResNet18Encoder(in_channels=3)

        # MobileNetV2 编码器
        # self.mobilenet_encoder = MobileNetV2Backbone()

        # Swin-Tiny 四级特征通道数
        # 56×56×96
        # 28×28×192
        # 14×14×384
        # 7×7×768

        # 2. U-Net 解码器

        nett_block_channel = 1280

        # 7 -> 14，融合 Stage 3
        self.up1 = UpBlock(
            in_channels=nett_block_channel,
            skip_channels=int(nett_block_channel // 2),
            out_channels=int(nett_block_channel // 2)
        )

        # 14 -> 28，融合 Stage 2
        self.up2 = UpBlock(
            in_channels=int(nett_block_channel // 2),
            skip_channels=int(nett_block_channel // 4),
            out_channels=int(nett_block_channel // 4)
        )

        # 28 -> 56，融合 Stage 1
        self.up3 = UpBlock(
            in_channels=int(nett_block_channel // 4),
            skip_channels=int(nett_block_channel // 8),
            out_channels=int(nett_block_channel // 8)
        )

        # 56 -> 112，无跳跃连接
        self.up4 = UpBlock(
            in_channels=int(nett_block_channel // 8),
            skip_channels=0,
            out_channels=int(nett_block_channel // 16)
        )

        # 112 -> 224，无跳跃连接
        self.up5 = UpBlock(
            in_channels=int(nett_block_channel // 16),
            skip_channels=0,
            out_channels=int(nett_block_channel // 32)
        )

        # 3. 分割预测头
        self.outc = nn.Conv2d(
            int(nett_block_channel // 32),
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

        # 1. Swin 编码器提取多尺度特征
        features = self.encoder(x)

        # ResNet18 四阶段特征
        r1, r2, r3, r4 = self.resnet_encoder(x)
        # r1, r2, r3, r4 = self.mobilenet_encoder(x)

        f1 = self._to_nchw(features[0], 96)
        f2 = self._to_nchw(features[1], 192)
        f3 = self._to_nchw(features[2], 384)
        f4 = self._to_nchw(features[3], 768)

        f1 = torch.cat([f1, r1], dim=1)
        f2 = torch.cat([f2, r2], dim=1)
        f3 = torch.cat([f3, r3], dim=1)
        f4 = torch.cat([f4, r4], dim=1)

        # 2. U-Net 解码
        x = self.up1(f4, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)

        x = self.up4(
            x,
            output_size=(input_size[0] // 2, input_size[1] // 2)
        )

        x = self.up5(
            x,
            output_size=input_size
        )

        # 3. 输出分割结果
        logits = self.outc(x)

        return logits


if __name__ == '__main__':

    model = UNet(
        n_channels=3,
        n_classes=2,
        pretrained=False,
        freeze_encoder=False
    )

    x = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        y = model(x)

    print("输入尺寸：", x.shape)
    print("输出尺寸：", y.shape)
