import torch
import torch_directml

device = torch_directml.device()

model = torch.nn.Conv2d(3, 16, 3, padding=1).to(device)
x = torch.randn(1, 3, 256, 256).to(device)

y = model(x)
print("Output OK:", y.shape)
