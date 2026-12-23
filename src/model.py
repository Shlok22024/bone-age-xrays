"""ResNet-50 image features combined with the child's sex."""
import torch
import torchvision


class BoneAgeNet(torch.nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.cnn = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        n = self.cnn.fc.in_features
        self.cnn.fc = torch.nn.Identity()
        self.sex = torch.nn.Linear(1, 32)
        self.head = torch.nn.Sequential(torch.nn.Linear(n + 32, 256),
                                        torch.nn.ReLU(), torch.nn.Linear(256, 1))

    def forward(self, x, male):
        features = torch.cat([self.cnn(x), torch.relu(self.sex(male))], 1)
        return self.head(features).squeeze(1)
