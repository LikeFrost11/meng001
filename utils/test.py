import torch
sd = torch.load(r'D:\devSoft\project\Pytorch-UNet-master\checkpoints\checkpoint_epoch5.pth', map_location='cpu')
print(sd.get('mask_values', [0, 1]))