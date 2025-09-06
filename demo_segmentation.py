# ===================== IMPORTS =====================
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# ===================== CLASS LABELS & COLORS =====================
CLASSES = {
    0: 'Background',
    1: 'Building',
    2: 'Road',
    3: 'Water'
}

CLASS_COLORS = {
    0: (0, 0, 0),       # black
    1: (255, 0, 0),     # red
    2: (0, 255, 0),     # green
    3: (0, 0, 255)      # blue
}

# ===================== LOAD MODEL =====================
MODEL_PATH = 'sar_segmentation_model.keras'  # <- Update if needed
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

model = load_model(MODEL_PATH, compile=False)
print(f"✅ Loaded model from {MODEL_PATH}")

# ===================== PREPROCESS IMAGE =====================
def load_and_preprocess_sar(image_path, target_size=256):
    img = Image.open(image_path).convert('L').resize((target_size, target_size))
    img_arr = np.array(img).astype(np.float32) / 255.0
    img_arr = img_arr[np.newaxis, ..., np.newaxis]
    return img_arr, img

# ===================== PREDICT =====================
def predict_segmentation(model, img_arr):
    prediction = model.predict(img_arr)
    class_map = np.argmax(prediction[0], axis=-1)
    return class_map

# ===================== COLORIZE =====================
def colorize_class_map(class_map, class_colors):
    h, w = class_map.shape
    color_image = np.zeros((h, w, 3), dtype=np.uint8)
    for label, color in class_colors.items():
        color_image[class_map == label] = color
    return color_image

# ===================== DISPLAY =====================
def display_segmentation(input_img, class_map_color):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(input_img, cmap='gray')
    plt.title('Input SAR Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(class_map_color)
    plt.title('Predicted Semantic Segmentation')
    plt.axis('off')
    plt.show()

# ===================== MAIN =====================
# Replace with your test image path
TEST_IMAGE_PATH = '"C:/Users/Hp/Downloads/archive/QXSLAB_SAROPT/Image/sar_256_oc_0.2/104.png"'  # <- Change to your SAR test image file

if not os.path.exists(TEST_IMAGE_PATH):
    raise FileNotFoundError(f"Test image not found at {TEST_IMAGE_PATH}")

# Process
input_arr, input_img_pil = load_and_preprocess_sar(TEST_IMAGE_PATH)
print("✅ Image loaded and preprocessed.")

class_map = predict_segmentation(model, input_arr)
print("✅ Segmentation predicted.")

color_map_img = colorize_class_map(class_map, CLASS_COLORS)
print("✅ Color map created.")

# Display
display_segmentation(input_img_pil, color_map_img)

# ===================== SAVE OUTPUT =====================
output_filename = 'segmentation_result.png'
Image.fromarray(color_map_img).save(output_filename)
print(f"✅ Result saved as {output_filename}")
