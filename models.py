import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_channels, out_channels, stride=1, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.residual = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()

        # 匹配形状变化时的尺寸调整
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.residual(x)
        if self.use_residual:
            out = out + self.shortcut(x)
        out = self.relu(out)
        return out
    
class ResNet18(nn.Module):
    def __init__(self, num_classes=10, use_residual=True):
        super().__init__()
        self.in_channels = 64
        self.use_residual = use_residual
        
        # CIFAR version
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                3,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)

        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)

        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)

        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    def _make_layer(
        self,
        out_channels,
        num_blocks,
        stride
    ):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, s, use_residual=self.use_residual))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
    
if __name__ == '__main__':
    num_classes = 10
    use_residual = True
    batch_size = 64
    resnet18 = ResNet18(num_classes=num_classes, use_residual=use_residual)
    dummpy_input = torch.randn(batch_size, 3, 32, 32) # CIFAR-10 输入尺寸
    print('🚀 打印网络架构:')
    print(resnet18)
    print('=' * 50)

    print(f'{"Input shape":<15}: {dummpy_input.shape}')
    print('=' * 50)
    print('🚀 Testing ResNet18 with residual connections:')
    with torch.no_grad():
        x = resnet18.conv1(dummpy_input)
        print(f'{"After conv1":<15}: {x.shape}')
        x = resnet18.layer1(x)
    with torch.no_grad():
        x = resnet18.conv1(dummpy_input)
        print(f'{"After conv1":<15}: {x.shape}')
        x = resnet18.layer1(x)
        print(f'{"After layer1":<15}: {x.shape}')
        x = resnet18.layer2(x)
        print(f'{"After layer2":<15}: {x.shape}')
        x = resnet18.layer3(x)
        print(f'{"After layer3":<15}: {x.shape}')
        x = resnet18.layer4(x)
        print(f'{"After layer4":<15}: {x.shape}')
        x = resnet18.avgpool(x)
        print(f'{"After avgpool":<15}: {x.shape}')
        x = torch.flatten(x, 1)
        print(f'{"After flatten":<15}: {x.shape}')
        out = resnet18.fc(x)
        print(f'{"Output shape":<15}: {out.shape}')
    print('=' * 50)
    
    print('🚀 Testing ResNet18 without residual connections:')
    try:
        resnet18_wo_residual = ResNet18(num_classes=num_classes, use_residual=False)
        with torch.no_grad():
            out_wo_residual = resnet18_wo_residual(dummpy_input)
            print(f'{"Output w/o residual":<15}: {out_wo_residual.shape}')
    except Exception as e:
        print(f'Error when testing ResNet18 without residual connections: {e}')
    print('=' * 50)