import torch
import cv2
import numpy as np
from models.RFDN import RFDN


device = 'cuda' if torch.cuda.is_available() else 'cpu'
scale = 4
model = RFDN(upscale=scale).to(device)
# model.load_state_dict(torch.load("./checkpoints/RFDN_lap_loss_X4_1060.pth", map_location=device)["model"])
# model.load_state_dict(torch.load("./checkpoints/latest.pth", map_location=device))
model.load_state_dict(torch.load("./checkpoints/latest.pth", map_location=device)["model"])
model.eval()

# img = cv2.imread('./DIV2K/DIV2K_valid_HR/0886.png')  # result-sobel-l1-lambda50.jpg
# img = cv2.resize(img, (img.shape[1] // scale, img.shape[0] // scale), interpolation=cv2.INTER_CUBIC)
img = cv2.imread('D:/Lenna.jpg')  # result-sobel-l1-lambda50.jpg  D:/Lenna.jpg
h, w = img.shape[:2]
if h % 8 != 0:
    img = cv2.copyMakeBorder(img,0, h % 8, 0, w % 8, cv2.BORDER_REPLICATE)
cv_res = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = torch.from_numpy(img).float().permute(2, 0, 1) / 255.
img = img.unsqueeze(0).to(device)

with torch.no_grad():
    sr = model(img)

sr = sr.squeeze(0).permute(1, 2, 0).cpu().numpy()
sr = (sr * 255).clip(0, 255).astype(np.uint8)
sr = cv2.cvtColor(sr, cv2.COLOR_RGB2BGR)
cv2.imwrite('sr_result_sob_mixed_x' + str(scale) + '.png', sr)
cv2.imwrite('cv_result_x' + str(scale) + '.png', cv_res)

