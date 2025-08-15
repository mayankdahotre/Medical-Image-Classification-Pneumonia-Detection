# Pneumonia Detection using Transfer Learning

This project detects **Pneumonia** from chest X-ray images using a **ResNet18 CNN** with transfer learning.

## Features
- Transfer learning with ResNet18
- Trained on Kaggle Chest X-Ray dataset
- Streamlit web interface for predictions
- High accuracy with minimal training time

## Dataset
Download: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)  
Place in `data/train`, `data/val`, `data/test` folders.

## How to Run
```bash
pip install -r requirements.txt
python train.py
python predict.py sample_image.jpg
streamlit run app.py
