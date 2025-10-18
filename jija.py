import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

model = load_model("fire_detection_model.h5")

IMG_SIZE = 128

def predict_fire(image_path):

    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0) 

    prediction = model.predict(img_array)[0][0]

    label = "FIRE 🔥" if prediction > 0.5 else "SAFE ✅"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    print(f"Prediction: {label} (Confidence: {confidence:.2f})")

    img_cv = cv2.imread(image_path)
    cv2.putText(img_cv, f"{label} ({confidence:.2f})", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255) if label=="FIRE 🔥" else (0,255,0), 2)
    cv2.imshow("Prediction", img_cv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

predict_fire("my.jpg")
