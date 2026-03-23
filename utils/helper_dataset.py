import torch
from torch.utils.data import sampler, DataLoader, SubsetRandomSampler
from torchvision import datasets, transforms

class UnNormalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        for t, m, s in zip(tensor, self.mean, self.std):
            t.mul_(s).add_(m)
        return tensor

def get_dataloaders_cifar10(batch_size, num_workers=0,
                            validation_fraction=None,
                            train_transforms=None,
                            test_transforms=None):

    if train_transforms is None:
        train_transforms = transforms.ToTensor()
        
    if test_transforms is None:
        test_transforms = transforms.ToTensor()

    train_dataset = datasets.CIFAR10(root='./data/cifar10', train=True, download=True,
                                     transform=train_transforms)
    
    test_dataset = datasets.CIFAR10(root='./data/cifar10', train=False, download=True,
                                    transform=test_transforms)
    
    if validation_fraction is not None:
        num_train = len(train_dataset)

        indices = list(range(num_train))

        split = int(validation_fraction * num_train)

        train_idx, valid_idx = indices[split:], indices[:split]

        train_sampler = SubsetRandomSampler(train_idx)

        valid_sampler = SubsetRandomSampler(valid_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                  sampler=train_sampler, num_workers=num_workers)
        
        valid_loader = DataLoader(train_dataset, batch_size=batch_size,
                                  sampler=valid_sampler, num_workers=num_workers)

    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                  shuffle=True, num_workers=num_workers)

    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
        
    if validation_fraction is not None:
        return train_loader, valid_loader, test_loader
    
    return train_loader, test_loader