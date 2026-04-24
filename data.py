import torch
from torchvision import datasets, transforms


def get_loaders(batch_size=128):
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))
    ])

    train_set=datasets.CIFAR10(root='./data',train=True,download=True,transform=transform)
    test_set=datasets.CIFAR10(root='./data',train=False,download=True,transform=transform)

    train_loader=torch.utils.data.DataLoader(train_set,batch_size=batch_size,shuffle=True)
    test_loader=torch.utils.data.DataLoader(test_set,batch_size=batch_size,shuffle=False)

    return train_loader,test_loader