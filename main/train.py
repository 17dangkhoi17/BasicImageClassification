import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.helper_train import *
from utils.helper_plot import *
from utils.helper_init import *
from utils.helper_dataset import *
from utils.helper_evaluate import *
from models import MainModel
import torch
import torch.optim as optim
import torchvision

def main(model_path=None, results_dir=None):
    RANDOM_SEED = 123
    BATCH_SIZE = 256
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.01
    MOMENTUM = 0.9
    WEIGHT_DECAY = 5e-4
    DEVICE = torch.device(get_device())
    set_all_seeds(RANDOM_SEED)

    train_transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize((64, 64)),
        torchvision.transforms.RandomCrop(64, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.RandomRotation(degrees=15),
        torchvision.transforms.ColorJitter(brightness=0.5),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])




    test_transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize((64, 64)),        
        torchvision.transforms.ToTensor(),                
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


    train_loader, valid_loader, test_loader = get_dataloaders_cifar10(
        batch_size=BATCH_SIZE,
        validation_fraction=0.1,
        train_transforms=train_transforms,
        test_transforms=test_transforms,
        num_workers=2)

    model = MainModel(num_classes=10)
    model = model.to(DEVICE)

    optimizer = optim.SGD(model.parameters(), momentum=MOMENTUM, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=5, verbose=True)

    minibatch_loss_list, train_acc_list, valid_acc_list = train_model(
        model=model,
        num_epochs=NUM_EPOCHS,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        device=DEVICE,
        scheduler=scheduler,
        scheduler_on='valid_acc',
        logging_interval=100,
        model_path=None)

    plot_training_loss(minibatch_loss_list=minibatch_loss_list,
                    num_epochs=NUM_EPOCHS,
                    iter_per_epoch=len(train_loader),
                    results_dir=None,
                    averaging_iterations=200)
    plt.show()

    plot_accuracy(train_acc_list=train_acc_list,
                valid_acc_list=valid_acc_list,
                results_dir=None)
    plt.ylim([60, 100])
    plt.show()


