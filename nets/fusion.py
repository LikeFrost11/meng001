import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """
    SE通道注意力机制
    输入:  [B, C, H, W]
    输出:  [B, C, H, W]
    """

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()

        hidden_channels = max(channels // reduction, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 全局平均池化
        weight = self.avg_pool(x)

        # 学习通道权重
        weight = self.fc(weight)

        # 通道加权
        return x * weight


class ResidualChannelAttentionFusion(nn.Module):
    """
    基于通道注意力的残差特征融合模块

    输入:
        x: [B, Cx, H, W]
        y: [B, Cy, H, W]

    输出:
        out: [B, Cx, H, W]

    结构:
        Concat(x, y)
            |
        3x3 Conv + BN + ReLU
            |
        Channel Attention
            |
        与 x 残差连接
            |
        ReLU
    """

    def __init__(self, in_channels_x, in_channels_y,
                 reduction=16):
        super(ResidualChannelAttentionFusion, self).__init__()

        # 特征融合卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(
                in_channels_x + in_channels_y,
                in_channels_x,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(in_channels_x),
            nn.ReLU(inplace=True)
        )

        # 通道注意力
        self.channel_attention = ChannelAttention(
            channels=in_channels_x,
            reduction=reduction
        )

        # 残差相加后的激活
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, y):

        # 检查输入特征尺寸
        if x.shape[0] != y.shape[0]:
            raise ValueError("x和y的Batch Size必须一致")

        if x.shape[2:] != y.shape[2:]:
            raise ValueError(
                f"x和y的空间尺寸必须一致，"
                f"当前x={x.shape[2:]}, y={y.shape[2:]}"
            )

        # 1. 通道拼接
        fused = torch.cat([x, y], dim=1)

        # 2. 3x3卷积进行特征融合
        fused = self.fusion_conv(fused)

        # 3. 通道注意力
        fused = self.channel_attention(fused)

        # 4. 残差连接
        # out = self.relu(x + fused)

        return fused