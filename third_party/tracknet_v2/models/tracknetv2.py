import torch
from torch import nn

from torchsummary import summary

class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 3), padding='same', act=True):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU() if act else nn.Identity()

    def forward(self, x):
        # 常规为conv -> bn -> relu, V2 为 conv -> relu -> bn
        # 这里为了与 TrackNetV2 的实现保持一致，使用 conv -> relu -> bn
        x = self.conv(x)
        x = self.relu(x)
        x = self.bn(x)
        return x


class TrackNetV2(nn.Module):
    def __init__(self):
        super(TrackNetV2, self).__init__()

        # VGG16
        # self.conv1 = Conv(3, 64)  输入3张灰度图
        self.conv1 = Conv(9, 64)  # 输入3张RGB图
        self.conv2 = Conv(64, 64)
        self.max_pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = Conv(64, 128)
        self.conv4 = Conv(128, 128)
        self.max_pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5 = Conv(128, 256)
        self.conv6 = Conv(256, 256)
        self.conv7 = Conv(256, 256)
        self.max_pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv8 = Conv(256, 512)
        self.conv9 = Conv(512, 512)
        self.conv10 = Conv(512, 512)

        # Deconv / UNet
        self.up_sample1 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv11 = Conv(768, 256)
        self.conv12 = Conv(256, 256)
        self.conv13 = Conv(256, 256)

        self.up_sample2 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv14 = Conv(384, 128)
        self.conv15 = Conv(128, 128)

        self.up_sample3 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv16 = Conv(192, 64)
        self.conv17 = Conv(64, 64)
        self.conv18 = nn.Conv2d(64, 3, kernel_size=(1, 1), padding='same')  # 输出3张图


    def forward(self, x):
        # VGG16
        x = self.conv1(x)
        x1 = self.conv2(x)
        x = self.max_pool1(x1)

        x = self.conv3(x)
        x2 = self.conv4(x)
        x = self.max_pool2(x2)

        x = self.conv5(x)
        x = self.conv6(x)
        x3 = self.conv7(x)
        x = self.max_pool3(x3)

        x = self.conv8(x)
        x = self.conv9(x)
        x = self.conv10(x)

        # Deconv / UNet
        x = self.up_sample1(x)
        x = torch.cat((x, x3), dim=1)  # Concatenate

        x = self.conv11(x)
        x = self.conv12(x)
        x = self.conv13(x)

        x = self.up_sample2(x)
        x = torch.cat((x, x2), dim=1)  # Concatenate

        x = self.conv14(x)
        x = self.conv15(x)

        x = self.up_sample3(x)
        x = torch.cat((x, x1), dim=1)  # Concatenate
        x = self.conv16(x)
        x = self.conv17(x)  
        x = self.conv18(x)  # 输出3张图

        x = torch.sigmoid(x)  # 使用sigmoid激活函数

        return x

class TrackNetV2_toOne(nn.Module):
    def __init__(self):
        super(TrackNetV2_toOne, self).__init__()

        # VGG16
        # self.conv1 = Conv(3, 64)  输入3张灰度图
        self.conv1 = Conv(9, 64)  # 输入3张RGB图
        self.conv2 = Conv(64, 64)
        self.max_pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = Conv(64, 128)
        self.conv4 = Conv(128, 128)
        self.max_pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5 = Conv(128, 256)
        self.conv6 = Conv(256, 256)
        self.conv7 = Conv(256, 256)
        self.max_pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv8 = Conv(256, 512)
        self.conv9 = Conv(512, 512)
        self.conv10 = Conv(512, 512)

        # Deconv / UNet
        self.up_sample1 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv11 = Conv(768, 256)
        self.conv12 = Conv(256, 256)
        self.conv13 = Conv(256, 256)

        self.up_sample2 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv14 = Conv(384, 128)
        self.conv15 = Conv(128, 128)

        self.up_sample3 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv16 = Conv(192, 64)
        self.conv17 = Conv(64, 64)
        self.conv18 = nn.Conv2d(64, 1, kernel_size=(1, 1), padding='same')  # 输出1张图


    def forward(self, x):
        # VGG16
        x = self.conv1(x)
        x1 = self.conv2(x)
        x = self.max_pool1(x1)

        x = self.conv3(x)
        x2 = self.conv4(x)
        x = self.max_pool2(x2)

        x = self.conv5(x)
        x = self.conv6(x)
        x3 = self.conv7(x)
        x = self.max_pool3(x3)

        x = self.conv8(x)
        x = self.conv9(x)
        x = self.conv10(x)

        # Deconv / UNet
        x = self.up_sample1(x)
        x = torch.cat((x, x3), dim=1)  # Concatenate

        x = self.conv11(x)
        x = self.conv12(x)
        x = self.conv13(x)

        x = self.up_sample2(x)
        x = torch.cat((x, x2), dim=1)  # Concatenate

        x = self.conv14(x)
        x = self.conv15(x)

        x = self.up_sample3(x)
        x = torch.cat((x, x1), dim=1)  # Concatenate
        x = self.conv16(x)
        x = self.conv17(x)  
        x = self.conv18(x)  # 输出3张图

        x = torch.sigmoid(x)  # 使用sigmoid激活函数

        return x

if __name__ == "__main__":
    model = TrackNetV2()
    summary(model, (9, 288, 512), device="cpu")
    print("Model summary completed.")
