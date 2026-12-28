import torch
import torch.nn as nn


class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1, act="silu"):
        padding = (kernel_size - 1) // 2
        act_layer = nn.SiLU(inplace=True) if act == "silu" else nn.ReLU(inplace=True)
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            act_layer,
        )


class SE(nn.Module):
    def __init__(self, in_ch, reduction=4):
        super().__init__()
        mid = max(1, in_ch // reduction)
        self.fc1 = nn.Conv2d(in_ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, in_ch, 1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        w = x.mean(dim=(2, 3), keepdim=True)
        w = self.fc2(self.act(self.fc1(w)))
        return x * torch.sigmoid(w)


class MBConv(nn.Module):
    """标准 MBConv：1x1 升维 -> 3x3 深度卷积 -> SE -> 1x1 降维"""
    def __init__(self, in_ch, out_ch, stride, expand_ratio, kernel_size=3, se_ratio=0.25):
        super().__init__()
        hidden = int(round(in_ch * expand_ratio))
        self.use_res = stride == 1 and in_ch == out_ch

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNAct(in_ch, hidden, 1, 1))
        layers.append(ConvBNAct(hidden, hidden, kernel_size, stride, groups=hidden))
        if se_ratio and se_ratio > 0:
            layers.append(SE(hidden, reduction=int(round(1 / se_ratio))))
        layers.append(nn.Conv2d(hidden, out_ch, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(out_ch))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        return x + out if self.use_res else out


class FusedMBConv(nn.Module):
    """Fused-MBConv：3x3 普通卷积升维 -> SE -> 1x1 降维"""
    def __init__(self, in_ch, out_ch, stride, expand_ratio, kernel_size=3, se_ratio=0.25):
        super().__init__()
        hidden = int(round(in_ch * expand_ratio))
        self.use_res = stride == 1 and in_ch == out_ch

        layers = [ConvBNAct(in_ch, hidden, kernel_size, stride)]
        if se_ratio and se_ratio > 0:
            layers.append(SE(hidden, reduction=int(round(1 / se_ratio))))
        layers.append(nn.Conv2d(hidden, out_ch, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(out_ch))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        return x + out if self.use_res else out


class EfficientNetV2Backbone(nn.Module):
    # (op, expand_ratio, out_ch, num_layers, stride, kernel, se_ratio)
    # EfficientNetV2-S 配置，共 8 个 stage (0~7)
    cfg = [
        # stage0: Conv3x3
        ["conv", 1, 24, 1, 2, 3, 0],
        # stage1: Fused-MBConv1
        ["fused", 1, 24, 2, 1, 3, 0],
        # stage2: Fused-MBConv4
        ["fused", 4, 48, 4, 2, 3, 0],
        # stage3: Fused-MBConv4
        ["fused", 4, 64, 4, 2, 3, 0],
        # stage4: MBConv4
        ["mb", 4, 128, 6, 2, 3, 0.25],
        # stage5: MBConv6
        ["mb", 6, 160, 9, 1, 3, 0.25],
        # stage6: MBConv6
        ["mb", 6, 256, 15, 2, 3, 0.25],
    ]

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList()
        in_ch = 3
        for idx, (op, t, c, n, s, k, se) in enumerate(self.cfg):
            stage = []
            for i in range(n):
                stride = s if i == 0 else 1
                if op == "conv":
                    stage.append(ConvBNAct(in_ch, c, k, stride))
                elif op == "fused":
                    stage.append(FusedMBConv(in_ch, c, stride, t, k, se))
                else:
                    stage.append(MBConv(in_ch, c, stride, t, k, se))
                in_ch = c
            self.stages.append(nn.Sequential(*stage))

        self.head_conv = ConvBNAct(in_ch, 1280, 1, 1)

    def forward(self, x):
        x = self.stages[0](x)   # 112x112x24
        x = self.stages[1](x)   # 112x112x24
        f3 = self.stages[2](x)  # 56x56x48   (stage2)
        f4 = self.stages[3](f3) # 28x28x64   (stage3)
        f5 = self.stages[4](f4) # 14x14x128  (stage4)
        f6 = self.stages[5](f5) # 14x14x160  (stage5)
        f7 = self.stages[6](f6) # 7x7x256    (stage6)
        return f3, f4, f5, f7


if __name__ == "__main__":
    model = EfficientNetV2Backbone()
    x = torch.randn(2, 3, 224, 224)
    f1, f2, f3, f4 = model(x)
    print("out1:", tuple(f1.shape))
    print("out2:", tuple(f2.shape))
    print("out3:", tuple(f3.shape))
    print("out4:", tuple(f4.shape))