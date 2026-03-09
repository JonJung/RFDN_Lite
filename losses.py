import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as t_models


class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = t_models.vgg16(pretrained=True).features
        self.slice = nn.Sequential()

        # 取前16层（到relu3_3)
        for i in range(16):
            self.slice.add_module(str(i), vgg[i])

        for param in self.slice.parameters():
            param.requires_grad = False

    def forward(self, x, y):
        x_vgg = self.slice(x)
        y_vgg = self.slice(y)
        return F.l1_loss(x_vgg, y_vgg)


def normalize_for_vgg(x):
    """
    :: VGG输入必须归一化到 ImageNet 格式
    :param x: pix2pix的输出格式
    :return: VGG的输入格式
    """
    x = (x + 1) / 2  # [-1, 1] -> [0, 1]
    mean = torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(x.device)
    std = torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(x.device)
    return (x - mean) / std


## Sobel 是强调方向梯度（x/y 边缘）
class SobelLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1],
                                [0, 0, 0],
                                [1, 2, 1]], dtype=torch.float32)
        self.weight_x = sobel_x.view(1, 1, 3, 3)
        self.weight_y = sobel_y.view(1, 1, 3, 3)

    def forward(self, pred, target):
        # 如果是RGB，转灰度
        if pred.shape[1] == 3:
            pred = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
            target = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]

        weight_x = self.weight_x.to(pred.device)
        weight_y = self.weight_y.to(pred.device)

        pred_x = F.conv2d(pred, weight_x, stride=1, padding=1)
        pred_y = F.conv2d(pred, weight_y, stride=1, padding=1)

        target_x = F.conv2d(target, weight_x, stride=1, padding=1)
        target_y = F.conv2d(target, weight_y, stride=1, padding=1)

        loss = F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)
        return loss


class LaplacianLoss(nn.Module):
    def __init__(self):
        super().__init__()
        laplacian_kernel = torch.tensor([[0, 1, 0],
                                         [1, -4, 1],
                                         [0, 1, 0]], dtype=torch.float32)
        self.weight = laplacian_kernel.view(1, 1, 3, 3)

    def forward(self, pred, target):
        if pred.shape[1] == 3:
            pred = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
            target = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]

        weight = self.weight.to(pred.device)

        pred_lap = F.conv2d(pred, weight, stride=1, padding=1)
        target_lap = F.conv2d(target, weight, stride=1, padding=1)

        loss = F.l1_loss(pred_lap, target_lap)
        return loss