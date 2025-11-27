# 🤟 ASL Sign Language Detection System

A simple machine learning project that detects American Sign Language (ASL) letters using deep learning.

## 👥 Team Members
- Nishtha (102317136)
- Kashish (102317116)

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
1. Go to: https://www.kaggle.com/datasets/ayuraj/asl-dataset/data
2. Download and extract the dataset
3. Place it in the `dataset/asl_alphabet/` folder
4. You should have folders: A, B, C, ..., Z

### 3. Train the Model
```bash
python train_model.py
```
This will:
- Load and preprocess all images
- Train a CNN model (takes 10-30 minutes)
- Save the trained model to `models/`
- Generate a training history plot

### 4. Run the Web Application
```bash
python app.py
```
Then open your browser and go to: http://127.0.0.1:5000

## 📁 Project Structure
```
asl-detection/
├── dataset/asl_alphabet/    # Dataset folder
├── models/                  # Trained models
├── uploads/                 # Uploaded images
├── templates/              # HTML files
├── static/                 # CSS files
├── train_model.py          # Training script
├── app.py                  # Flask application
└── requirements.txt        # Dependencies
```

## 🎯 Features
- **Image Upload**: Upload ASL sign images for detection
- **Webcam Detection**: Real-time detection using your webcam
- **Top 3 Predictions**: Shows confidence scores
- **User-Friendly Interface**: Simple and clean design

## 🛠️ Tech Stack
- **TensorFlow**: Deep learning framework
- **Flask**: Web framework
- **OpenCV**: Image processing
- **NumPy**: Numerical computing

## 📊 Model Architecture
- Input: 64x64 RGB images
- 3 Convolutional blocks with MaxPooling
- Dropout layers for regularization
- Dense layers for classification
- Softmax output for 26 classes (A-Z)

## 🎓 How It Works
1. **Data Loading**: Reads images from dataset folders
2. **Preprocessing**: Resizes to 64x64, normalizes pixel values
3. **Training**: Uses CNN to learn features
4. **Prediction**: Classifies new images into A-Z letters

## 📝 Usage Tips
- Use clear images with good lighting
- Center your hand in the frame
- Try different hand positions for better results
- Webcam works best with plain background

## 🐛 Troubleshooting

**Model not found error:**
```bash
python train_model.py
```

**Webcam not working:**
- Allow camera permissions in your browser
- Check if another app is using the camera

**Low accuracy:**
- Train for more epochs
- Use more training data
- Ensure images are clear and well-lit

## 📧 Contact
For questions or issues, contact the team members.