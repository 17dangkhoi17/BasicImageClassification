import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from torchvision import transforms
from PIL import Image
from utils.helper_evaluate import *
from utils.helper_init import *
from utils.helper_plot import *
from utils.helper_train import *
from models.model import MainModel

def main(model_path='.\\models\\pretrained_model.pth', sample_path='data\\sample'):
    DEVICE = torch.device(get_device())

    preprocess = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    model = MainModel(num_classes=10)
    model.load_state_dict(torch.load(model_path))
    model.to(DEVICE)
    model.eval()

    class_names = ['airplane',
                'automobile',
                'bird',
                'cat',
                'deer',
                'dog',
                'frog',
                'horse',
                'ship',
                'truck']
    
    with torch.no_grad():

        for img_name in os.listdir(sample_path):
            image_path = os.path.join(sample_path, img_name)
            image = Image.open(image_path).convert('RGB')
            input_tensor = preprocess(image)
            input_batch = input_tensor.unsqueeze(0).to(DEVICE)

            output = model(input_batch)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)

            predicted_idx = torch.argmax(probabilities).item()
            predicted_class = class_names[predicted_idx]
            confidence = probabilities[predicted_idx].item()
            confidence = confidence * 100

            print(f"Predict: {predicted_class}")
            print(f"Confidence: {confidence:.2f}%")

if __name__ == '__main__':
    main()