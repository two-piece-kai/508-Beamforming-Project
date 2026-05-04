import torch.nn as nn
import torch.nn.functional as F
import torch
import numpy as np
import torchvision


class MimoNet(nn.Module):
    def load(path, n_labels):
        net = MimoNet(n_labels)
        net.load_state_dict(
            torch.load(path, weights_only=True, map_location=torch.device("cpu"))
        )
        net.eval()
        return net

    def predict_beam(self, sampled_beams):
        sampled_beams.shape = (1, 1, sampled_beams.shape[0], sampled_beams.shape[1])
        sampled_beams = torch.tensor(sampled_beams).type(torch.FloatTensor)
        sampled_beams = self.input_transform(sampled_beams)
        pred = self(sampled_beams)
        _, predicted = torch.max(pred, 1)
        predicted = predicted.detach().numpy()[0]
        predicted_coord = np.unravel_index(predicted, (64, 16))
        return predicted_coord, predicted

    def __init__(self, n_labels):
        super().__init__()

        self.input_transform = torch.jit.script(
            torch.nn.Sequential(
                torchvision.transforms.Resize(size=(128, 128)),
            )
        )

        self.pool = nn.MaxPool2d(2, 2)
        self.conv1 = nn.Conv2d(1, 16, 9)
        self.conv2 = nn.Conv2d(16, 32, 7)
        self.conv3 = nn.Conv2d(32, 64, 5)
        self.conv4 = nn.Conv2d(64, 128, 3)
        self.fc1 = nn.Linear(4608, 2048)
        self.fc4 = nn.Linear(2048, n_labels)
        self.norm1 = nn.BatchNorm2d(16)
        self.norm2 = nn.BatchNorm2d(32)
        self.norm3 = nn.BatchNorm2d(64)
        self.norm4 = nn.BatchNorm2d(128)

        self.reflect_pad = nn.ReflectionPad2d(16)

    def forward(self, x):
        x = self.reflect_pad(x)
        x = self.pool(F.relu(self.norm1(self.conv1(x))))
        x = self.pool(F.relu(self.norm2(self.conv2(x))))
        x = self.pool(F.relu(self.norm3(self.conv3(x))))
        x = self.pool(F.relu(self.norm4(self.conv4(x))))
        x = torch.flatten(x, 1)
        x = F.dropout(F.relu(self.fc1(x)))
        x = F.dropout(F.relu(self.fc4(x)))
        return x

    def initialize(self):
        nn.init.xavier_uniform(self.linear.weight.data)
        self.linear.bias.data.zero_()
