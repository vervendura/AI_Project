import json
import os
import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("image_classifier.keras")
with open("classes.json", encoding="utf-8") as f:
    idx_to_class = {int(k): v for k, v in json.load(f).items()}

def predict_image(image_path, threshold=0.7):
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return

    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to read image: {image_path}")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # important: match training color order
    img = cv2.resize(img, (128, 128))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    probs = model.predict(img, verbose=0)[0]
    best = int(np.argmax(probs))
    confidence = float(probs[best])

    print("Class probabilities:")
    for i, p in enumerate(probs):
        print(f"  {idx_to_class[i]}: {p:.2%}")

    if confidence < threshold:
        print("The model is not confident / this class may not be in the training data")
    else:
        print(f"Prediction: {idx_to_class[best]} ({confidence:.2%})")

predict_image("Cat.jpg")