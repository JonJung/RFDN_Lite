import os
import cv2
import random
import torch
import numpy as np
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset


import cv2
import numpy as np
import random
import torch
from scipy.ndimage import gaussian_filter

def random_mixed_degradation(hr_img, scale=4):
    """
    输入 hr_img: numpy array, [H, W, C], 归一化到 [0, 1]
    """
    lr = hr_img.copy()

    # 1. 随机模糊 (Blur)
    if random.random() > 0.5:
        sigma = random.uniform(0.2, 1.0)  # 0.2, 1.5
        lr = gaussian_filter(lr, sigma=[sigma, sigma, 0])

    # 2. 随机下采样 (Resize)
    h, w = lr.shape[:2]
    interp_methods = [cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_AREA]
    method = random.choice(interp_methods)
    lr = cv2.resize(lr, (w // scale, h // scale), interpolation=method)

    # 3. 随机噪声 (Noise)
    if random.random() > 0.5:
        noise_level = random.uniform(0, 0.02)  # 0, 0.05
        noise = np.random.normal(0, noise_level, lr.shape)
        lr = np.clip(lr + noise, 0, 1)

    # 4. 随机JPEG压缩 (JPEG Artifacts)
    if random.random() > 0.5:
        quality = random.randint(80, 95)  # 70, 95
        result, encimg = cv2.imencode('.jpg', lr * 255, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        lr = cv2.imdecode(encimg, 1) / 255.0

    return lr


def compact_rfdn_degradation(hr_img, scale=4):
    # 20% 的概率保留纯 Cubic，维持基础 PSNR 性能
    if random.random() < 0.2:
        h, w = hr_img.shape[:2]
        return cv2.resize(hr_img, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)

    # 其余 80% 概率进行轻度盲退化
    lr = hr_img.copy()

    # 1. 轻度模糊
    if random.random() > 0.5:
        sigma = random.uniform(0.2, 0.8)  # 较小的 sigma
        lr = gaussian_filter(lr, sigma=[sigma, sigma, 0])

    # 2. 随机插值下采样 (最关键：让模型不再死记硬背 Cubic)
    h, w = lr.shape[:2]
    method = random.choice([cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_AREA])
    lr = cv2.resize(lr, (w // scale, h // scale), interpolation=method)

    # 3. 极轻微噪声 (防止实测时原图带噪导致的崩溃)
    if random.random() > 0.7:
        noise_level = random.uniform(0, 0.01)
        lr = np.clip(lr + np.random.normal(0, noise_level, lr.shape), 0, 1)

    return lr


img_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')

class SRDataset(Dataset):
    def __init__(self, hr_dir, scale=2, patch_size=48):
        self.hr_paths = [
            os.path.join(hr_dir, x) for x in os.listdir(hr_dir)
            if x.lower().endswith(img_extensions)
        ]
        self.scale = scale
        self.path_size = patch_size

    def __len__(self):
        return len(self.hr_paths)

    def __getitem__(self, idx):
        hr = cv2.imread(self.hr_paths[idx])
        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)

        h, w, _ = hr.shape
        ps = self.path_size

        # 随机裁剪 HR patch
        x = random.randint(0, w - ps)
        y = random.randint(0, h - ps)
        hr_patch = hr[y:y+ps, x:x+ps]
        hr_patch = hr_patch.astype(np.float32) / 255.0

        # #下采样生成LR
        # lr_patch = cv2.resize(hr_patch,
        #                       (ps // self.scale, ps // self.scale),
        #                       interpolation=cv2.INTER_CUBIC)
        lr_patch = compact_rfdn_degradation(hr_patch, scale=self.scale)
        # lr_patch = random_mixed_degradation(hr_patch, scale=self.scale)

        # 转tensor
        hr_patch = torch.from_numpy(hr_patch).float().permute(2, 0, 1)
        lr_patch = torch.from_numpy(lr_patch).float().permute(2, 0, 1)

        return lr_patch, hr_patch