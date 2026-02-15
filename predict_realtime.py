import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# ==============================
# Load trained model
# ==============================
model = tf.keras.models.load_model("asl_model.h5")

# Class names (must match training order)
class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
               'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
               'del', 'nothing', 'space']

img_size = 64

# ==============================
# MediaPipe Hand Detection
# ==============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

# ==============================
# Prediction smoothing
# ==============================
predictions_buffer = []
buffer_size = 10

# ==============================
# Start Webcam
# ==============================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Define ROI
    x1, y1 = 100, 100
    x2, y2 = 400, 400

    roi = frame[y1:y2, x1:x2]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Convert ROI to RGB for MediaPipe
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    result = hands.process(roi_rgb)

    if result.multi_hand_landmarks:

        # Preprocess image
        img = cv2.resize(roi, (img_size, img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img / 255.0
        img = np.reshape(img, (1, img_size, img_size, 3))

        prediction = model.predict(img, verbose=0)
        confidence = np.max(prediction)
        class_index = np.argmax(prediction)

        if confidence > 0.8:
            predictions_buffer.append(class_index)

        if len(predictions_buffer) > buffer_size:
            predictions_buffer.pop(0)

        if len(predictions_buffer) > 0:
            final_index = max(set(predictions_buffer),
                              key=predictions_buffer.count)
            label = class_names[final_index]
        else:
            label = "Detecting..."

    else:
        label = "No Hand Detected"
        predictions_buffer.clear()

    # Display prediction
    cv2.putText(frame, f"Prediction: {label}", (50, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
