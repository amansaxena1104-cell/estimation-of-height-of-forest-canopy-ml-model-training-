import torch
from model_unet import UNet

model = UNet()

x = torch.randn(1,4,224,224)

y = model(x)

print("Output shape:", y.shape)