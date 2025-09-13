from torch import nn
from torchvision import models

def model(pretrained=True):
    model = models.resnet18(pretrained=pretrained)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model