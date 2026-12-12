from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms


class FruitNetwork(nn.Module):
    def __init__(self, input_size, num_classes):
        super(FruitNetwork, self).__init__()
        self.input_layer = nn.Linear(input_size, 256)
        self.output_layer = nn.Linear(256, num_classes)
        self.activation = nn.ReLU()

    def forward(self, x):
        u = self.activation(self.input_layer(x))
        u = self.output_layer(u)
        return u


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load():
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.fc = nn.Identity()
    resnet.eval()

    saved = torch.load(Path(__file__).resolve().parents[1] / 'models' / 'fruit_net.pt', map_location='cpu')
    model = FruitNetwork(512, len(saved['classes']))
    model.load_state_dict(saved['model'])
    return resnet, model, saved['classes']


def predict(img, resnet, model):
    x = transform(img.convert('RGB')).unsqueeze(0)      
    with torch.no_grad():
        return torch.softmax(model(resnet(x)), dim=1)[0]
