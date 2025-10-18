import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("fire_detection_model.h5")

IMG_SIZE = 128

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    img_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img_array = img_resized.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    label = "FIRE 🔥" if prediction > 0.5 else "SAFE ✅"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    color = (0, 0, 255) if label == "FIRE 🔥" else (0, 255, 0)
    cv2.putText(frame, f"{label} ({confidence:.2f})", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("Live Fire Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
