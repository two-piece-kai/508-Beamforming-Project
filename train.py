import numpy as np

import torch.nn as nn
import torch.nn.functional as F
import torch

from PIL import Image

import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms

from util.net import MimoNet

root = "ds_test"

n_labels = 64 * 16


def train(n_labels):

    device = torch.device(
        # We support Apple Silicon/MPS because we aren't animals
        "mps"
        if torch.backends.mps.is_available()
        # And lower-tier platforms like CUDA too I guess
        else "cuda:0"
        if torch.cuda.is_available()
        # Good luck everybody else !!! <3
        else "cpu"
    )

    print(f"using backend: {device}")

    dataset = ImageFolder(
        root=root,
        transform=transforms.Compose(
            [transforms.ToTensor(), transforms.Resize(size=(128, 128))]
        ),
        loader=Image.open,
    )
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
    )

    net = MimoNet(n_labels)
    net.eval()
    net.to(device)
    net.train()

    # PyTorch crashes out if you change this BTW
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

    for epoch in range(1024):  # loop over the dataset multiple times
        running_loss = 0.0
        total = 0
        correct = 0

        for i, data in enumerate(loader):
            inputs, labels = data

            # we need to do this because PyTorch does a little trolling with the labels (assigns its own internal labels)
            # so this step is needed for prediction indices to be spatially consistent and predictable
            for idx, v in enumerate(labels):
                labels[idx] = float(dataset.classes[v])

            labels_og = labels

            inputs = inputs.to(device)
            labels = F.one_hot(labels, num_classes=n_labels).type(torch.FloatTensor)
            labels = labels.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            if i % 4 == 0:  # print every 4 mini-batches
                print(f"[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 4:.3f}")
                running_loss = 0.0
            if i % 32 == 31:  # print every 32 mini-batches
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                labels_og = labels_og.to(device)
                correct += (predicted == labels_og.to(device)).sum().item()

                lbl = labels_og.cpu().detach().numpy()
                prd = predicted.cpu().detach().numpy()

                lbl = np.unravel_index(lbl, (64, 16))
                prd = np.unravel_index(prd, (64, 16))

                dist_correct = (
                    2.5
                    > np.sqrt(
                        np.pow(lbl[:][0] - prd[:][0], 2)
                        + np.pow(lbl[:][1] - prd[:][1], 2)
                    )
                ).sum()

                print(
                    f"Current network accuracy: \n\tTop-1: {100 * correct // total} %\n\tClose to correct: {100 * dist_correct // total} %"
                )

                total = 0
                correct = 0

        torch.save(net.state_dict(), "mimo-net.tch")

    print("Finished Training")


train(n_labels)
