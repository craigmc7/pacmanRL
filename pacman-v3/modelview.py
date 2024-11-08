from model import Linear_QNet
import torch

model = Linear_QNet(15,256,5)
model.load_state_dict(torch.load("pacman-v3/model/model.pth",weights_only=True))
print(model.eval())