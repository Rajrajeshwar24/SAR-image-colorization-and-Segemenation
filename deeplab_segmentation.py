import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, Activation
from tensorflow.keras.layers import AveragePooling2D, UpSampling2D, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.applications import ResNet50
import matplotlib.pyplot as plt
import cv2

# Configuration
class Config:
    def __init__(self):
        self.SAR_DIR = os.path.join(os.getcwd(), 'static', 'uploads')
        self.LABEL_DIR = os.path.join(os.getcwd(), 'static', 'truth')
        self.WEIGHTS_PATH = os.path.join(os.getcwd(), 'sar_deeplab_model.weights.h5')
        self.IMAGE_SIZE = (256, 256)
        self.CLASSES = {
            0: "Background",
            1: "Building",
            2: "Road",
            3: "Water",
            4: "Vegetation"
        }
        self.NUM_CLASSES = len(self.CLASSES)

config = Config()

def deeplabv3_plus(input_shape=(256, 256, 1), num_classes=5):
    """DeepLabV3+ architecture for semantic segmentation"""
    inputs = Input(shape=input_shape)
    x = Conv2D(3, (1, 1), padding='same', name='input_adapter')(inputs)

    # Backbone: ResNet50
    backbone = ResNet50(weights=None, include_top=False, input_tensor=x)
    skip_connection = backbone.get_layer('conv2_block3_out').output
    x = backbone.get_layer('conv4_block6_out').output

    # Atrous Spatial Pyramid Pooling (ASPP)
    b1 = Conv2D(256, 1, padding='same', use_bias=False)(x)
    b1 = BatchNormalization()(b1)
    b1 = Activation('relu')(b1)

    b2 = Conv2D(256, 3, padding='same', dilation_rate=6, use_bias=False)(x)
    b2 = BatchNormalization()(b2)
    b2 = Activation('relu')(b2)

    b3 = Conv2D(256, 3, padding='same', dilation_rate=12, use_bias=False)(x)
    b3 = BatchNormalization()(b3)
    b3 = Activation('relu')(b3)

    b4 = AveragePooling2D(pool_size=(x.shape[1], x.shape[2]))(x)
    b4 = Conv2D(256, 1, use_bias=False)(b4)
    b4 = BatchNormalization()(b4)
    b4 = Activation('relu')(b4)
    b4 = UpSampling2D(size=(x.shape[1], x.shape[2]), interpolation='bilinear')(b4)

    x = Concatenate()([b1, b2, b3, b4])
    x = Conv2D(256, 1, use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # Decoder
    x = UpSampling2D(size=(4, 4), interpolation='bilinear')(x)

    skip = Conv2D(48, 1, padding='same', use_bias=False)(skip_connection)
    skip = BatchNormalization()(skip)
    skip = Activation('relu')(skip)

    x = Concatenate()([x, skip])
    x = Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x = Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    outputs = Conv2D(num_classes, 1, activation='softmax')(x)

    return Model(inputs, outputs, name="DeepLabV3Plus")

def load_and_preprocess_image(image_path, target_size=(256, 256)):
    """Load and preprocess a single image"""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Could not read image at {image_path}')
    
    image = cv2.resize(image, target_size)
    image = image.astype(np.float32) / 255.0
    return image

def create_colored_mask(prediction, num_classes=5):
    """Create a colored segmentation mask"""
    colors = [
        [0, 0, 0],      # Background (black)
        [255, 0, 0],    # Building (red)
        [0, 255, 0],    # Road (green)
        [0, 0, 255],    # Water (blue)
        [255, 255, 0]   # Vegetation (yellow)
    ]
    
    mask = np.zeros((*prediction.shape, 3), dtype=np.uint8)
    for i in range(num_classes):
        mask[prediction == i] = colors[i]
    return mask

def segment_image(image_path, model):
    """Segment a single image using the DeepLabV3+ model"""
    # Load and preprocess image
    image = load_and_preprocess_image(image_path)
    
    # Make prediction
    pred = model.predict(image[np.newaxis, ..., np.newaxis])[0]
    pred_mask = np.argmax(pred, axis=-1)
    
    # Create colored mask
    colored_mask = create_colored_mask(pred_mask)
    
    # Create overlay
    original = cv2.imread(image_path)
    original = cv2.resize(original, (256, 256))
    overlay = cv2.addWeighted(original, 0.7, colored_mask, 0.3, 0)
    
    return overlay, colored_mask, pred_mask

def save_segmentation_results(image_path, model, output_dir='static/results'):
    """Process an image and save the segmentation results"""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get filename without extension
    filename = os.path.splitext(os.path.basename(image_path))[0]
    
    # Generate segmentation
    overlay, mask, pred_mask = segment_image(image_path, model)
    
    # Save results
    overlay_path = os.path.join(output_dir, f'{filename}_segmentation_overlay.png')
    mask_path = os.path.join(output_dir, f'{filename}_segmentation_mask.png')
    
    cv2.imwrite(overlay_path, overlay)
    cv2.imwrite(mask_path, mask)
    
    return {
        'overlay_path': f'results/{filename}_segmentation_overlay.png',
        'mask_path': f'results/{filename}_segmentation_mask.png'
    }

if __name__ == "__main__":
    # Initialize model and load weights
    model = deeplabv3_plus()
    model.load_weights(config.WEIGHTS_PATH)
    
    # Test on a sample image
    test_image = os.path.join(config.SAR_DIR, 'sample.png')
    try:
        results = save_segmentation_results(test_image, model)
        print('Segmentation completed successfully!')
        print('Results saved at:')
        for key, path in results.items():
            print(f'{key}: {path}')
    except Exception as e:
        print(f'Error processing image: {str(e)}')