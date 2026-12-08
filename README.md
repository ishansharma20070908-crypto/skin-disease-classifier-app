# Skin Disease Classifier (HAM10000)

An end-to-end deep learning web application that classifies dermatoscopic skin lesion images across 7 diagnostic categories from the **HAM10000** dataset.

**Live App:** [skin-disease-classifier-app.streamlit.app](https://skin-disease-classifier-app.streamlit.app)

## Features
- **Model Architecture:** Fine-tuned **EfficientNet-B0** (`E4_efficientnet_b0.pt`) trained on the HAM10000 dataset.
- **7-Class Probability Breakdown:** Outputs the top predicted condition alongside confidence scores for `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`.
- **Cross-Device Web Interface:** Built with **Streamlit** and **PyTorch** for instant inference on both mobile and desktop browsers.

## Tech Stack
- **Deep Learning:** Python, PyTorch, Torchvision (`EfficientNet-B0`)
- **Web App & Hosting:** Streamlit, Streamlit Community Cloud, GitHub

> **Disclaimer:** This project is an educational AI prototype trained on HAM10000 and is not intended for clinical or medical diagnosis.
