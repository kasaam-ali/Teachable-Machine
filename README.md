# 👨‍🏫Teachable Machine 📠🎰

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Streamlit](https://img.shields.io/badge/Made_with-Streamlit-FF4B4B)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)

A web-based teachable machine that allows users to upload images, train a custom classification model, and make predictions in real-time. Built with FastAPI backend (PyTorch, scikit-learn) and Streamlit frontend.

## 🌟 Features

- 📤 **Upload images** for multiple classes
- 📊 **View dataset statistics** with progress indicators
- 🧠 **Train model** using MobileNetV3 feature extraction + Logistic Regression
- 💾 **Download trained model** as pickle file
- 🖼️ **Make predictions** via image upload or webcam
- 📡 **Real-time training logs** via Server-Sent Events
- 💫 **Responsive UI** with confidence breakdown visualization

## 🔧 Tech Stack

### Backend
- ⚡ **FastAPI** - Modern web framework
- 🔥 **PyTorch & Torchvision** - MobileNetV3 feature extractor
- 📊 **scikit-learn** - Logistic Regression classifier
- 🖼️ **Pillow** - Image processing
- 🦄 **Uvicorn** - ASGI server

### Frontend
- 🎈 **Streamlit** - Interactive web app framework
- 🌐 **Requests** - HTTP client for API communication
- 🖼️ **Pillow** - Image handling

## 📦 Installation

### Prerequisites
- 🐍 Python 3.8+
- 🔧 Git

### Clone the repository
```bash
git clone <repository-url>
cd teachable_machine
```

### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Frontend Setup
```bash
cd ../frontend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## ▶️ Usage

### Start Backend
```bash
cd backend
uvicorn main:app --reload
```
The API will be available at `http://localhost:8000`.

### Start Frontend
```bash
cd frontend
streamlit run app.py
```
The Streamlit UI will open at `http://localhost:8501`.

### Docker (Optional)
*(Note: docker-compose.yml is currently empty; manual setup recommended.)*

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check (simple message) 💚 |
| GET | `/health` | Returns status and model readiness ❤️ |
| GET | `/dataset-stats` | Returns per-class image counts and status 📈 |
| POST | `/upload-sample` | Upload images for a specific class 📤 |
| POST | `/train` | Train model (returns SSE logs) 🚂 |
| POST | `/predict` | Upload image for prediction 🔍 |
| GET | `/download-model` | Download the trained `model.pkl` 💾 |

## ⚙️ How It Works

1. **🔍 Feature Extraction**: Images are passed through a pretrained MobileNetV3 (weights from ImageNet) with the classifier removed, outputting a feature vector.
2. **🏷️ Classification**: A Logistic Regression model is trained on the extracted features.
3. **📡 Training**: The backend streams training progress via Server-Sent Events.
4. **🎯 Prediction**: The same feature extractor generates features for the input image, and the Logistic Regression model predicts the class.

## 📁 Dataset Structure

Images should be organized in the `backend/dataset` folder:
```
dataset/
    class_a/
        img1.jpg
        img2.jpg
    class_b/
        img1.png
        ...
```
Each subdirectory represents a class.

## 💾 Model File

After training, a `model.pkl` file is saved in the backend directory containing:
- 🤖 **model**: The trained LogisticRegression classifier
- 🏷️ **classes**: List of class names

## 🤝 Contributing

Feel free to submit issues or pull requests.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- 💡 Inspired by Google's Teachable Machine
- 🧠 Uses pretrained models from torchvision