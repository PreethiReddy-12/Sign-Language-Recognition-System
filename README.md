# Sign Language Recognition System

A real-time Sign Language Recognition system built using:

- Python
- OpenCV
- TensorFlow
- MediaPipe

## Features

- Real-time ASL alphabet detection
- Hand detection using MediaPipe
- Confidence-based filtering
- Prediction smoothing for stability

## Project Structure

- train_model.py → Trains the CNN model
- predict_realtime.py → Runs real-time webcam prediction
- requirements.txt → Project dependencies

## How to Run

1. Install dependencies:

pip install -r requirements.txt

2. Train the model:

python train_model.py

3. Run real-time detection:

python predict_realtime.py

Press 'Q' to quit the application.

## Dataset

ASL Alphabet Dataset from Kaggle:
https://www.kaggle.com/datasets/grassknoted/asl-alphabet
