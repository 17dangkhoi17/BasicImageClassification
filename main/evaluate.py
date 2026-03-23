import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.model import MainModel
from utils.helper_dataset import *
from utils.helper_evaluate import *
from utils.helper_init import *
from utils.helper_plot import *
from utils.helper_train import *
import torch
import torchvision

def main(model_path='models\\pretrained_model.pth'):
    RANDOM_SEED = 123
    BATCH_SIZE = 256
    device = torch.device(get_device()) 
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


    __, __, test_loader = get_dataloaders_cifar10(
        batch_size=BATCH_SIZE,
        validation_fraction=0.1,
        train_transforms=train_transforms,
        test_transforms=test_transforms,
        num_workers=2)

    model = MainModel(num_classes=10)
    model.load_state_dict(torch.load(model_path))
    model.to(device)
    model.cpu()

    unnormalizer = UnNormalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    class_dict = {0: 'airplane',
                1: 'automobile',
                2: 'bird',
                3: 'cat',
                4: 'deer',
                5: 'dog',
                6: 'frog',
                7: 'horse',
                8: 'ship',
                9: 'truck'}
    
    show_examples(model=model, data_loader=test_loader, unnormalizer=unnormalizer, class_dict=class_dict)
    plt.show()

    mat = compute_confusion_matrix(model=model, data_loader=test_loader, device=torch.device('cpu'))
    plot_confusion_matrix(mat, class_names=class_dict.values())
    plt.show()

if __name__ == '__main__':
    main()
