import os
import numpy as np
import torch
from itertools import product

def compute_accuracy(model, data_loader, device):
    
    with torch.no_grad():

        model.eval()
        
        correct = 0
        total = 0

        for i, (images, labels) in enumerate(data_loader):

            images = images.to(device)
            labels = labels.float().to(device)

            logits = model(images)
            _, predicted = torch.max(logits, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum()
        
        return correct.float() / total * 100
    

def compute_confusion_matrix(model, data_loader, device):
    
    all_targets, all_predictions = [], []

    with torch.no_grad():

        model.eval()

        for i, (features, targets) in enumerate(data_loader):

            features = features.to(device)
            targets = targets
            logits = model(features)
            _, predicted = torch.max(logits, 1)
            all_targets.extend(targets.to('cpu'))
            all_predictions.extend(predicted.to('cpu'))
        
    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)

    classes = np.unique(np.concatenate((all_targets, all_predictions)))
    if classes.shape[0] == 1:
        if classes[0] == 0:
            classes = np.array([0, classes[0] + 1])
        else:   
            classes = np.array([classes[0] - 1, classes[0]])
    n_labels = classes.shape[0]
    lst = []
    z = list(zip(all_targets, all_predictions))
    for comb in product(classes, repeat=2):
        lst.append(z.count(comb))
    mat = np.array(lst)[:, None].reshape(n_labels, n_labels)

    return mat