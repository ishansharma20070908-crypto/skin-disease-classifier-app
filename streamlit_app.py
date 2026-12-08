import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="Skin Disease Classifier", page_icon="🩺", layout="centered")

CLASSES = [
    ("akiec", "Actinic keratoses / Intraepithelial carcinoma"),
    ("bcc", "Basal cell carcinoma"),
    ("bkl", "Benign keratosis-like lesions"),
    ("df", "Dermatofibroma"),
    ("mel", "Melanoma"),
    ("nv", "Melanocytic nevi (Mole)"),
    ("vasc", "Vascular lesions"),
]

@st.cache_resource
def load_model():
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    checkpoint = torch.load("E4_efficientnet_b0.pt", map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        model.load_state_dict(state)
    else:
        model = checkpoint
    model.eval()
    return model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.title("Skin Disease Classifier (HAM10000)")
st.write("Upload a clear skin lesion photo to get predictions from your trained EfficientNet-B0 model.")
st.caption("Disclaimer: Educational AI prototype trained on HAM10000—not a medical diagnosis.")

uploaded_file = st.file_uploader("Choose an image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        model = load_model()
        tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)

    results = sorted(
        [(CLASSES[i][1], CLASSES[i][0], float(probs[i]) * 100) for i in range(len(CLASSES))],
        key=lambda x: x[2],
        reverse=True,
    )

    top_name, top_code, top_conf = results[0]
    st.success(f"**Top Prediction:** {top_name} (`{top_code}`) — **{top_conf:.2f}%** confidence")

    st.subheader("All Class Probabilities")
    for name, code, pct in results:
        st.write(f"**{name}** (`{code}`): {pct:.2f}%")
        st.progress(min(max(pct / 100.0, 0.0), 1.0))
