import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True)
        )


class InvertedResidual(nn.Module):
    def __init__(self, in_ch, out_ch, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_ch = int(round(in_ch * expand_ratio))
        self.use_res_connect = self.stride == 1 and in_ch == out_ch

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_ch, hidden_ch, kernel_size=1))
        layers.extend([
            ConvBNReLU(hidden_ch, hidden_ch, kernel_size=3, stride=stride, groups=hidden_ch),
            nn.Conv2d(hidden_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2Backbone(nn.Module):
    cfg = [
        [1, 16, 1, 1],   # Stage 1
        [6, 24, 2, 2],   # Stage 2
        [6, 32, 3, 2],   # Stage 3
        [6, 64, 4, 2],   # Stage 4
        [6, 96, 3, 1],   # Stage 5
        [6, 160, 3, 2],  # Stage 6
        [6, 320, 1, 1],  # Stage 7
    ]

    def __init__(self, width_mult=1.0):
        super().__init__()
        input_ch = int(round(32 * width_mult))
        self.stem = ConvBNReLU(3, input_ch, kernel_size=3, stride=2)

        self.stages = nn.ModuleList()
        for t, c, n, s in self.cfg:
            output_ch = int(round(c * width_mult))
            stage = []
            for i in range(n):
                stride = s if i == 0 else 1
                stage.append(InvertedResidual(input_ch, output_ch, stride, t))
                input_ch = output_ch
            self.stages.append(nn.Sequential(*stage))

    def forward(self, x):
        x = self.stem(x)              # 112x112
        x = self.stages[0](x)         # Stage 1: 112x112x16
        c2 = self.stages[1](x)        # Stage 2: 56x56x24
        c3 = self.stages[2](c2)       # Stage 3: 28x28x32
        c4 = self.stages[3](c3)       # Stage 4: 14x14x64
        c5 = self.stages[4](c4)       # Stage 5: 14x14x96
        c6 = self.stages[5](c5)       # Stage 6: 7x7x160
        c7 = self.stages[6](c6)       # Stage 7: 7x7x320
        return c2, c3, c5, c7


if __name__ == "__main__":
    model = MobileNetV2Backbone()
    x = torch.randn(2, 3, 224, 224)
    f2, f3, f5, f7 = model(x)
    print("Stage 2:", tuple(f2.shape))
    print("Stage 3:", tuple(f3.shape))
    print("Stage 5:", tuple(f5.shape))
    print("Stage 7:", tuple(f7.shape))