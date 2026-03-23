import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.model import MainModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRETRAINED_MODEL_PATH = "D:\\DAP391m_Final_Project\\models\\pretrained_model.pth"


def load_model(model_path):
    model = MainModel(num_classes=10)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def predict(image, model):
    preprocess = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
    class_names = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 'Dog', 'Frog', 'Horse', 'Ship', 'Truck']
    predicted_idx = torch.argmax(probabilities).item()
    return class_names[predicted_idx], probabilities[predicted_idx].item() * 100


st.title("CIFAR-10 Image Classification Demo")

st.session_state.model = load_model(PRETRAINED_MODEL_PATH)
st.write("✅ Pretrained Model Loaded Successfully!")

with st.container():
    buttons_col1, buttons_col2, buttons_col3, buttons_col4 = st.columns(4)

    with buttons_col1:
        demo_sample = buttons_col1.button("Demo Sample Images")
        if demo_sample:
            st.session_state.demo_sample = True
            st.session_state.show_accuracy = False
            st.session_state.show_confusion_matrix = False
            st.session_state.show_training_loss = False

    with buttons_col2:
        show_accuracy = buttons_col2.button("Show Accuracy Image")
        if show_accuracy:
            st.session_state.demo_sample = False
            st.session_state.show_accuracy = True
            st.session_state.show_confusion_matrix = False
            st.session_state.show_training_loss = False

    with buttons_col3:
        show_confusion_matrix = buttons_col3.button("Show Confusion Matrix")
        if show_confusion_matrix:
            st.session_state.demo_sample = False
            st.session_state.show_accuracy = False
            st.session_state.show_confusion_matrix = True
            st.session_state.show_training_loss = False

    with buttons_col4:
        show_training_loss = buttons_col4.button("Show Training Loss")
        if show_training_loss:
            st.session_state.demo_sample = False
            st.session_state.show_accuracy = False
            st.session_state.show_confusion_matrix = False
            st.session_state.show_training_loss = True

st.markdown("---")

if st.session_state.get("demo_sample", False):
    demo_sample_path = "D:\\DAP391m_Final_Project\\data\\sample"
    for img_name in os.listdir(demo_sample_path):
        image_path = os.path.join(demo_sample_path, img_name)
        image = Image.open(image_path).convert("RGB")
        st.image(image, caption=f"{img_name}", use_container_width=True)
        predicted_class, confidence = predict(image, st.session_state.model)
        st.write(f"**Prediction:** {predicted_class}")
        st.write(f"**Confidence:** {confidence:.2f}%")
elif st.session_state.get("show_accuracy", False):
    accuracy_img = Image.open("D:\\DAP391m_Final_Project\\data\\results\\accuracy.png")
    st.image(accuracy_img, caption="Model Accuracy", use_container_width=True)
elif st.session_state.get("show_confusion_matrix", False):
    conf_matrix_img = Image.open("D:\\DAP391m_Final_Project\\data\\results\\conn.png")
    st.image(conf_matrix_img, caption="Confusion Matrix", use_container_width=True)
elif st.session_state.get("show_training_loss", False):
    loss_img = Image.open("D:\\DAP391m_Final_Project\\data\\results\\loss.png")
    st.image(loss_img, caption="Training Loss Curve", use_container_width=True)