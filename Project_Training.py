import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten, Dense,
                                     Input, Dropout)

DATASET_PATH = "dataset/"

datagen = ImageDataGenerator(
    rescale=1/255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
)

train_data = datagen.flow_from_directory(
    DATASET_PATH, target_size=(128, 128), batch_size=32,
    class_mode="categorical", subset="training"
)
val_data = datagen.flow_from_directory(
    DATASET_PATH, target_size=(128, 128), batch_size=32,
    class_mode="categorical", subset="validation", shuffle=False
)

num_classes = train_data.num_classes
print("Классы:", train_data.class_indices)
idx_to_class = {v: k for k, v in train_data.class_indices.items()}
with open("classes.json", "w", encoding="utf-8") as f:
    json.dump(idx_to_class, f, ensure_ascii=False)

model = Sequential([
    Input(shape=(128, 128, 3)),
    Conv2D(32, 3, activation="relu"), MaxPooling2D(),
    Conv2D(64, 3, activation="relu"), MaxPooling2D(),
    Conv2D(128, 3, activation="relu"), MaxPooling2D(),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(num_classes, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy",
              metrics=["accuracy"])
model.fit(train_data, validation_data=val_data, epochs=15)

loss, acc = model.evaluate(val_data)
print(f"accuracy: {acc:.2f}")
model.save("image_classifier.keras")