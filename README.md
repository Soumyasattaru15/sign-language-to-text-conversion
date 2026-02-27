# 🤟 SignSpeak AI — ASL Sign Language to Text Converter

An AI-powered system that converts **American Sign Language (ASL)** hand gestures into real-time text using computer vision and deep learning.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-red.svg)

## ✨ Features

- **Real-time gesture recognition** via webcam using MediaPipe hand tracking
- **CNN-based classification** trained on ASL alphabet dataset from Hugging Face
- **Live camera feed** with hand landmark overlay
- **Sentence builder** — accumulates detected letters into words and sentences
- **Modern web UI** with dark glassmorphism theme
- **Confidence thresholding** — only shows predictions with high confidence
- **Stability buffer** — prevents accidental letter additions

## 🏗️ Architecture

```
Camera → OpenCV → MediaPipe Hand Detection → 21 Landmarks (63 features)
    → CNN Classifier → Predicted Letter → Sentence Builder → Web UI
```

## 📁 Project Structure

```
sign-language-to-text-conversion/
├── run.py                    # Main entry point (run this!)
├── requirements.txt          # Python dependencies
├── README.md
├── data/
│   ├── download_dataset.py   # Download & preprocess ASL dataset
│   ├── X_train.npy           # (generated) Training landmarks
│   ├── y_train.npy           # (generated) Training labels
│   ├── X_test.npy            # (generated) Test landmarks
│   └── y_test.npy            # (generated) Test labels
├── model/
│   ├── train_model.py        # CNN model training
│   ├── evaluate_model.py     # Model evaluation
│   └── asl_model.keras       # (generated) Trained model
└── app/
    ├── app.py                # Flask web server
    ├── hand_detector.py      # MediaPipe hand detection
    ├── gesture_recognizer.py # Gesture classification
    ├── templates/
    │   └── index.html        # Web UI
    └── static/
        └── style.css         # Styling
```

---

## 🚀 How to Run — Step by Step

### Prerequisites

- **Python 3.9+** installed ([Download Python](https://www.python.org/downloads/))
- **Webcam** connected to your computer
- **pip** (comes with Python)

### Step 1: Open Terminal

Open **Command Prompt** or **PowerShell** and navigate to the project folder:

```bash
cd d:\sign-language-to-text-conversion
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it:

```bash
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# On Windows (Command Prompt):
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> ⏱️ This may take 5-10 minutes depending on your internet speed (TensorFlow is large).

### Step 4: Run the Application

```bash
python run.py
```

This single command will automatically:

1. **Download the ASL dataset** from Hugging Face (first run only, ~2-5 min)
2. **Extract hand landmarks** using MediaPipe (first run only, ~5-10 min)
3. **Train the CNN model** (first run only, ~2-5 min)
4. **Start the web server** and open your browser

### Step 5: Use the App

1. Your browser will open at **http://localhost:5000**
2. **Allow camera access** when prompted
3. **Show ASL hand signs** to your camera
4. The detected letter appears on screen with a confidence score
5. Hold a sign steady for ~1 second to add it to the text
6. Use **Clear** and **⌫ Backspace** buttons to edit text
7. Press **Ctrl+C** in the terminal to stop the server

---

## 📋 Running Individual Steps Manually

If you prefer to run each step separately:

### Download & Preprocess Dataset Only

```bash
python data/download_dataset.py
```

### Train Model Only

```bash
python model/train_model.py
```

### Evaluate Model

```bash
python model/evaluate_model.py
```

### Start Web Server Only

```bash
python app/app.py
```

---

## 🔤 Supported ASL Signs

The system recognizes **26 ASL alphabet letters** (A-Z) plus:
- **Space** — adds a space between words
- **Delete** — removes the last character
- **Nothing** — no action (rest position)

> **Note:** Letters J and Z require motion in real ASL. This system recognizes them from their key pose/frame.

## 🛠️ Tech Stack

| Technology  | Purpose                        |
| ----------- | ------------------------------ |
| TensorFlow  | CNN model training & inference |
| MediaPipe   | Hand landmark detection        |
| OpenCV      | Camera capture & processing    |
| Flask       | Web server                     |
| Hugging Face| ASL dataset source             |
| NumPy       | Data processing                |
| scikit-learn| Model evaluation               |

## 📊 Model Details

- **Input**: 21 hand landmarks × 3 coordinates = 63 features
- **Architecture**: Conv1D → BatchNorm → MaxPool → Dense → Softmax
- **Output**: 29 classes (A-Z + del/nothing/space)
- **Training**: Early stopping + learning rate scheduling

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not detected | Check webcam connection, try `cv2.VideoCapture(1)` |
| Low accuracy | Ensure good lighting, hold signs clearly |
| Import errors | Make sure virtual environment is activated |
| CUDA errors | TensorFlow will fall back to CPU automatically |
| Port already in use | Change port in `run.py` or kill the process on port 5000 |

---

## 📜 License

This project is for educational purposes. The ASL alphabet dataset is sourced from Hugging Face.

## 🙏 Acknowledgments

- [MediaPipe](https://google.github.io/mediapipe/) by Google for hand landmark detection
- [Hugging Face Datasets](https://huggingface.co/datasets) for the ASL alphabet dataset
- [TensorFlow](https://www.tensorflow.org/) for deep learning framework
