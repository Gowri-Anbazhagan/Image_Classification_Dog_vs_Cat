import numpy as np
import tensorflow as tf
import cv2
import os
import random
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 📂 Set Dataset Path (Change this to your dataset folder)
DATASET_PATH = r"C:\Users\GOWRI\OneDrive\Desktop\cat-dog-classify\dataset"

# 🚀 Define Image Size and Batch Size
IMG_SIZE = 100
BATCH_SIZE = 32

# 🖼️ Data Augmentation for Better Training
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# 🎯 Build the CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),  # Helps prevent overfitting
    Dense(1, activation='sigmoid')  # Binary classification (dog/cat)
])

# 🛠️ Compile the Model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 🎓 Train the Model
model.fit(train_data, validation_data=val_data, epochs=10)

# 💾 Save the Model
model.save("cat_dog_model.keras")

# 🚀 Load the Model for Prediction
model = load_model("cat_dog_model.keras")

# 🎯 Function to Predict Image Class (Dog or Cat)
def predict_image(image_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0  # Normalize
    image = np.expand_dims(image, axis=0)  # Reshape for model input

    prediction = model.predict(image)[0][0]  # Get prediction score

    # 🐱🐶 Classification Logic
    if prediction > 0.5:
        label = "DOG"
    else:
        label = "CAT"

    # 🖼️ Show Image with Prediction
    plt.imshow(cv2.imread(image_path)[:, :, ::-1])  # Convert BGR to RGB for correct display
    plt.title(f"Predicted: {label}")
    plt.axis("off")
    plt.show()

    print(f"The model predicts this image is a: {label}")

# 🏆 Example: Predict an Image from Your Dataset
test_image_path = r"C:\Users\GOWRI\OneDrive\Desktop\cat-dog-classify\dataset\dogs\dog.100.jpg"  # Change this path
predict_image(test_image_path)
