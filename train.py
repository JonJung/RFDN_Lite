import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sr_dataset import SRDataset
from models.RFDN import RFDN
from losses import SobelLoss, LaplacianLoss
import os
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import math


# ====== 配置 ======
is_pretrain = True
latest_path = './checkpoints/latest.pth'
scale = 4
batch_size = 4   # 8
patch_size = 64  # 48 32
num_epochs = 2400 # 200, 1000
lr_step_size = 200
model_save_step_size = 10
lr = 1e-4
lambda_lap = 0.2
lambda_sob = 0.1
device = 'cuda' if torch.cuda.is_available() else 'cpu'
train_hr_dir = './DIV2K/DIV2K_train_HR'

def calc_psnr(sr, hr, max_val=1.0):
    mse = nn.functional.mse_loss(sr, hr)
    if mse == 0:
        return 100
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
    return psnr

def train():
    # ====== 数据 ======
    dataset = SRDataset(train_hr_dir, scale, patch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # ====== 模型 ======
    model = RFDN(upscale=scale).to(device)
    start_epoch = 1
    if is_pretrain:
        if os.path.exists(latest_path):
            checkpoint = torch.load(latest_path, map_location=device)
            model.load_state_dict(checkpoint["model"])
            start_epoch = checkpoint["epoch"]
            # model.load_state_dict(checkpoint)
            # start_epoch = 1000
            print(f"Resuming from epoch {start_epoch}")

    # ====== 损失函数 ======
    criterion = nn.L1Loss()
    # laplacian_loss = LaplacianLoss()
    sobel_loss = SobelLoss()

    # ====== 优化器 ======
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=lr_step_size, gamma=0.4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1000, 1200, 2400], gamma=0.5)
    writer = SummaryWriter(log_dir="./logs")

    # ====== 训练 ======
    for epoch in range(start_epoch, num_epochs + 1):
        model.train()
        epoch_loss = 0
        epoch_psnr = 0
        pbar = tqdm(loader)
        for lr_img, hr_img in pbar:
            lr_img = lr_img.to(device)
            hr_img = hr_img.to(device)

            sr = model(lr_img)
            sr = torch.clamp(sr, 0, 1)

            l1_loss = criterion(sr, hr_img)
            # lap_loss = laplacian_loss(sr, hr_img) * lambda_lap
            sob_loss = sobel_loss(sr, hr_img) * lambda_sob
            loss = l1_loss + sob_loss
            # loss = l1_loss

            psnr = calc_psnr(sr, hr_img)
            epoch_psnr += psnr

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

            pbar.set_description(f"Epoch {epoch} Loss {loss.item():.4f}")

        avg_loss = epoch_loss / len(loader)
        avg_psnr = epoch_psnr / len(loader)
        print(f"Epoch {epoch} Avg Loss {avg_loss:.4f}, Avg PSNR {avg_psnr:.4f}")
        writer.add_scalar("Loss/train", avg_loss, epoch)
        writer.add_scalar("PSNR/train", avg_psnr, epoch)
        scheduler.step()
        # 打印当前epoch的学习率
        current_lr = optimizer.param_groups[0]['lr']
        if epoch % lr_step_size == 0:
            print(f'Epoch [{epoch}/{num_epochs}], Loss: {avg_loss:.6f}, LR: {current_lr:.6f}')

        # 每10 epoch 保存一次
        if epoch % model_save_step_size == 0:
            torch.save({"epoch": epoch, "model": model.state_dict()}, f"./checkpoints/RFDN_sob_loss_mixed_X4_{epoch}.pth")
            torch.save({"epoch": epoch, "model": model.state_dict()}, f"./checkpoints/latest.pth")
    writer.close()


if __name__ == "__main__":
    # model_net = RFDN(upscale=scale).to(device)
    # total_params = sum(p.numel() for p in model_net.parameters() if p.requires_grad)
    # print(f"Total number of parameters: {total_params}")
    train()