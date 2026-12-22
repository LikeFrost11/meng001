import torch.nn as nn
import torch


# 定义ResNet18/34的残差结构，为2个3x3的卷积
class BasicBlock(nn.Module):
    # 判断残差结构中，主分支的卷积核个数是否发生变化，不变则为1
    expansion = 1

    # init()：进行初始化，申明模型中各层的定义
    # downsample=None对应实线残差结构，否则为虚线残差结构
    def __init__(self, in_channel, out_channel, stride=1, downsample=None, **kwargs):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        # 使用批量归一化
        self.bn1 = nn.BatchNorm2d(out_channel)
        # 使用ReLU作为激活函数
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.downsample = downsample
        # 添加的SE模块 todo
        # self.se = SE_Block(inchannel=out_channel)

    # forward()：定义前向传播过程,描述了各层之间的连接关系
    def forward(self, x):
        # 残差块保留原始输入
        identity = x
        # 如果是虚线残差结构，则进行下采样
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        # -----------------------------------------
        out = self.conv2(out)
        out = self.bn2(out)
        # 添加SE模块
        # out = self.se(out)
        # 主分支与shortcut分支数据相加
        out += identity
        out = self.relu(out)

        return out


class ResNet18Encoder(nn.Module):
    def __init__(self, in_channels=3):
        super(ResNet18Encoder, self).__init__()

        # Stem
        self.conv1 = nn.Conv2d(
            in_channels, 64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        # ResNet18四个阶段
        self.in_channel = 64

        self.layer1 = self._make_layer(
            out_channel=64,
            block_num=2,
            stride=1
        )

        self.layer2 = self._make_layer(
            out_channel=128,
            block_num=2,
            stride=2
        )

        self.layer3 = self._make_layer(
            out_channel=256,
            block_num=2,
            stride=2
        )

        self.layer4 = self._make_layer(
            out_channel=512,
            block_num=2,
            stride=2
        )

    def _make_layer(self, out_channel, block_num, stride):
        downsample = None

        # 当通道数或空间尺寸发生变化时，
        # shortcut分支需要进行下采样
        if stride != 1 or self.in_channel != out_channel:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channel,
                    out_channel,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channel)
            )

        layers = []

        # 第一个BasicBlock负责尺寸和通道变换
        layers.append(
            BasicBlock(
                self.in_channel,
                out_channel,
                stride=stride,
                downsample=downsample
            )
        )

        self.in_channel = out_channel

        # 后续BasicBlock不改变尺寸和通道
        for _ in range(1, block_num):
            layers.append(
                BasicBlock(
                    self.in_channel,
                    out_channel
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        # 四个阶段
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        return x1, x2, x3, x4

if __name__ == '__main__':
    model = ResNet18Encoder(in_channels=3)

    x = torch.randn(8, 3, 224, 224)

    features = model(x)

    for i, feature in enumerate(features):
        print(
            f"Stage {i + 1}: {feature.shape}"
        )