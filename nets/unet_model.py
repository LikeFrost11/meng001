
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from nets.efficienet import EfficientNetV2Backbone
from nets.fusion import ResidualChannelAttentionFusion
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

        # # MobileNetV2 编码器
        # self.mobilenet_encoder = MobileNetV2Backbone()
        #
        # # EfficientNeV2 编码器
        # self.efficient_encoder = EfficientNetV2Backbone()

        # Swin-Tiny 四级特征通道数
        # 56×56×96
        # 28×28×192
        # 14×14×384
        # 7×7×768



        swin = [768, 384, 192, 96]
        # swin = [0, 0, 0, 0]
        cnn = [0, 0, 0, 0]

        # cnn = [512, 256, 128, 64] #resnet18
        # cnn = [320, 96, 32, 24] #mobilenetv2
        # cnn = [256, 128, 64, 48]  # EfficientNetV2-S

        # 四个阶段分别创建独立的融合模块
        self.fusions = nn.ModuleList([

            # Stage 1
            ResidualChannelAttentionFusion(
                in_channels_x=96,
                in_channels_y=64
            ),

            # Stage 2
            ResidualChannelAttentionFusion(
                in_channels_x=192,
                in_channels_y=128
            ),

            # Stage 3
            ResidualChannelAttentionFusion(
                in_channels_x=384,
                in_channels_y=256
            ),

            # Stage 4
            ResidualChannelAttentionFusion(
                in_channels_x=768,
                in_channels_y=512
            )

        ])

        # 2. U-Net 解码器


        # 7 -> 14，融合 Stage 3
        self.up1 = UpBlock(
            in_channels=swin[0] + cnn[0],
            skip_channels=int(swin[1] + cnn[1]),
            out_channels=int(swin[1] + cnn[1])
        )

        # 14 -> 28，融合 Stage 2
        self.up2 = UpBlock(
            in_channels=int(swin[1] + cnn[1]),
            skip_channels=int(swin[2] + cnn[2]),
            out_channels=int(swin[2] + cnn[2])
        )

        # 28 -> 56，融合 Stage 1
        self.up3 = UpBlock(
            in_channels=int(swin[2] + cnn[2]),
            skip_channels=int(swin[3] + cnn[3]),
            out_channels=int(swin[3] + cnn[3])
        )

        # 56 -> 112，无跳跃连接
        self.up4 = UpBlock(
            in_channels=int(swin[3] + cnn[3]),
            skip_channels=0,
            out_channels=int(48)
        )

        # 112 -> 224，无跳跃连接
        self.up5 = UpBlock(
            in_channels=int(64),
            skip_channels=0,
            out_channels=int(32)
        )

        # 3. 分割预测头
        self.outc = nn.Conv2d(
            int(48),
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

        # CNN 四阶段特征
        r1, r2, r3, r4 = self.resnet_encoder(x)
        # r1, r2, r3, r4 = self.mobilenet_encoder(x)
        # r1, r2, r3, r4 = self.efficient_encoder(x)


        f1 = self._to_nchw(features[0], 96)
        f2 = self._to_nchw(features[1], 192)
        f3 = self._to_nchw(features[2], 384)
        f4 = self._to_nchw(features[3], 768)

        f1 = self.fusions[0](f1, r1)
        f2 = self.fusions[1](f2, r2)
        f3 = self.fusions[2](f3, r3)
        f4 = self.fusions[3](f4, r4)

        # 2. U-Net 解码
        x = self.up1(f4, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)

        x = self.up4(
            x,
            output_size=input_size
        )

        # x = self.up5(
        #     x,
        #     output_size=input_size
        # )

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
