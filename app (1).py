import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
from PIL import Image
import gradio as gr

# ==============================
# DEVICE
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# DENSENET MODEL (CLASSIFICATION)
# ==============================
model = models.densenet121(weights=None)

num_ftrs = model.classifier.in_features
model.classifier = nn.Sequential(
    nn.Linear(num_ftrs, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 1),
    nn.Sigmoid()
)

model.load_state_dict(torch.load("pcos_densenet.pt", map_location=device))
model.to(device)
model.eval()

# ==============================
# IMAGE TRANSFORMS (SAME AS TRAINING)
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==============================
# GRAD-CAM CLASS
# ==============================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, x):
        self.model.zero_grad()
        output = self.model(x)
        output.backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1)

        cam = F.relu(cam)
        cam = cam.squeeze().cpu().detach().numpy()
        cam = cv2.resize(cam, (224, 224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam

gradcam = GradCAM(model, model.features.denseblock4)

# ==============================
# PREDICTION FUNCTION
# ==============================
def predict(image):
    image = image.convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # ---- Prediction ----
    with torch.no_grad():
        prob = model(input_tensor).item()

    # IMPORTANT:
    # Your trained model learned:
    # HIGH probability -> NORMAL
    # LOW probability  -> PCOS
    if prob >= 0.5:
        label = "Normal Ovary"
        confidence = prob
    else:
        label = "PCOS Detected"
        confidence = 1 - prob

    # ---- Grad-CAM ----
    cam = gradcam.generate(input_tensor)

    img_np = np.array(image.resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    result = f"{label} (Confidence: {confidence:.2f})"
    return overlay, result

# ==============================
# GRADIO INTERFACE
# ==============================
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Ovarian Ultrasound Image"),
    outputs=[
        gr.Image(label="Grad-CAM Attention Map"),
        gr.Textbox(label="PCOS Prediction")
    ],
    title="PCOS Detection using DenseNet-121 with Grad-CAM",
    description=(
        "This application predicts PCOS from ovarian ultrasound images using a DenseNet-121 model. "
        "Grad-CAM highlights image regions that influenced the model's decision. "
        "The heatmap represents model attention and does NOT perform follicle segmentation."
    )
)

iface.launch()
