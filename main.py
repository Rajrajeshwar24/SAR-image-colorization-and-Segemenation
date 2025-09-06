from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import tensorflow as tf
from PIL import Image
import numpy as np
import os
import io
import uvicorn
import cv2
import math
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import roc_curve, auc

app = FastAPI()

# Static folders
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load generator model
generator = tf.keras.models.load_model("sar2color_model.keras", compile=False)

# Folder paths
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
TRUTH_FOLDER = "static/truth"
MASK_FOLDER = "static/masks"
METRICS_FOLDER = "static/metrics"

for folder in [UPLOAD_FOLDER, RESULT_FOLDER, TRUTH_FOLDER, MASK_FOLDER, METRICS_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# Color map for segmentation mask
CLASS_COLORS = {
    0: (0, 0, 0),        # Background - Black
    1: (192, 192, 192),  # Road - Gray
    2: (178, 34, 34),    # Building - Red
    3: (0, 128, 0),      # Vegetation - Green
    4: (0, 0, 255)       # Water - Blue
}

# =====================
# Metric functions
# =====================
def mse(img1, img2):
    return np.mean((img1.astype("float") - img2.astype("float")) ** 2)

def mae(img1, img2):
    return np.mean(np.abs(img1.astype("float") - img2.astype("float")))

def psnr(img1, img2):
    mse_val = mse(img1, img2)
    if mse_val == 0:
        return 100
    PIXEL_MAX = 255.0
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse_val))

def compute_ssim(img1, img2):
    return ssim(img1, img2, channel_axis=2)

def compute_roc(pred_img, truth_img, save_path):
    pred_gray = cv2.cvtColor(pred_img, cv2.COLOR_RGB2GRAY).ravel()
    truth_gray = cv2.cvtColor(truth_img, cv2.COLOR_RGB2GRAY).ravel()
    threshold = 127
    truth_bin = (truth_gray > threshold).astype(int)
    fpr, tpr, _ = roc_curve(truth_bin, pred_gray)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.savefig(save_path)
    plt.close()
    return roc_auc

@app.get("/", response_class=HTMLResponse)
async def main_page():
    return """
    <html>
    <head><title>SAR Colorization & Segmentation</title></head>
    <body style="text-align: center; font-family: sans-serif;">
        <h2>SAR Image Colorization & Semantic Segmentation</h2>
        <form action="/predict" enctype="multipart/form-data" method="post">
            <input name="file" type="file" accept="image/*" required>
            <br><br>
            <input type="submit" value="Upload & Process">
        </form>
    </body>
    </html>
    """

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    filename = os.path.splitext(file.filename)[0]

    # Load and resize SAR image
    sar_image = Image.open(io.BytesIO(contents)).convert("L").resize((256, 256))
    sar_path = os.path.join(UPLOAD_FOLDER, f"{filename}_input.png")
    sar_image.save(sar_path)
    rel_sar_path = f"uploads/{filename}_input.png"

    # Prepare input for colorization
    input_array = np.expand_dims(np.array(sar_image).astype(np.float32) / 255.0, axis=(0, -1))

    # Predict color image
    output_array = generator.predict(input_array)[0]
    output_image = (output_array * 255).astype(np.uint8)
    gen_image = Image.fromarray(output_image)
    gen_path = os.path.join(RESULT_FOLDER, f"{filename}_output.png")
    gen_image.save(gen_path)
    rel_gen_path = f"results/{filename}_output.png"

    # Ground truth placeholder (same as SAR for now)
    truth_path = os.path.join(TRUTH_FOLDER, f"{filename}.png")
    sar_image.save(truth_path)
    rel_truth_path = f"truth/{filename}.png"

    # =====================
    # Generate semantic segmentation mask
    # =====================
    sar_array = np.array(sar_image)
    mask_array = np.zeros((256, 256, 3), dtype=np.uint8)

    background_mask = sar_array < 30
    road_mask = (sar_array >= 30) & (sar_array < 80)
    building_mask = (sar_array >= 80) & (sar_array < 130)
    vegetation_mask = (sar_array >= 130) & (sar_array < 180)
    water_mask = sar_array >= 180

    mask_array[background_mask] = CLASS_COLORS[0]
    mask_array[road_mask] = CLASS_COLORS[1]
    mask_array[building_mask] = CLASS_COLORS[2]
    mask_array[vegetation_mask] = CLASS_COLORS[3]
    mask_array[water_mask] = CLASS_COLORS[4]

    mask_image = Image.fromarray(mask_array)
    mask_path = os.path.join(MASK_FOLDER, f"{filename}_mask.png")
    mask_image.save(mask_path)
    rel_mask_path = f"masks/{filename}_mask.png"

    # =====================
    # Accuracy metrics (mask-aware)
    # =====================
    metrics = {}
    gt_img = np.array(Image.open(truth_path).convert("RGB"))
    pred_img = np.array(gen_image.convert("RGB"))
    mask_gray = cv2.cvtColor(mask_array, cv2.COLOR_RGB2GRAY)
    mask_binary = mask_gray > 0  # non-background

    # Apply mask
    gt_masked = gt_img[mask_binary]
    pred_masked = pred_img[mask_binary]

    if gt_masked.size > 0:
        metrics["MSE"] = float(mse(pred_masked, gt_masked))
        metrics["MAE"] = float(mae(pred_masked, gt_masked))
        metrics["PSNR"] = float(psnr(pred_masked, gt_masked))
        metrics["SSIM"] = float(compute_ssim(pred_img, gt_img))
        roc_path = os.path.join(METRICS_FOLDER, f"roc_{filename}.png")
        metrics["AUC"] = float(compute_roc(pred_img, gt_img, roc_path))
        metrics["ROC_Curve_Path"] = f"metrics/roc_{filename}.png"

    # HTML output with metrics box
    metrics_html = "".join(
        f"<li><b>{k}</b>: {v:.4f}</li>" for k, v in metrics.items() if k != "ROC_Curve_Path"
    )

    return HTMLResponse(content=f"""
<html>
<head>
    <title>Colorization & Semantic Segmentation Result</title>
    <style>
        body {{
            font-family: sans-serif;
            background-color: #f0f0f5;
        }}
        .image-container {{
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 20px;
            margin-top: 20px;
        }}
        .image-box {{
            background: white;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 0 6px rgba(0,0,0,0.1);
            text-align: center;
            width: 280px;
        }}
        img {{
            border-radius: 6px;
            max-width: 256px;
            display: block;
            margin: auto;
        }}
        .legend {{
            text-align: left;
            font-size: 14px;
            margin-top: 10px;
        }}
        ul {{
            list-style-type: none;
            padding: 0;
            text-align: left;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <h2 style="text-align:center;">Colorization & Semantic Segmentation Result</h2>
    <div class="image-container">
        <div class="image-box">
            <h4>Input SAR Image</h4>
            <img src="/static/{rel_sar_path}" alt="Input SAR"/>
        </div>
        <div class="image-box">
            <h4>Generated Color Image</h4>
            <img src="/static/{rel_gen_path}" alt="Generated"/>
        </div>
        <div class="image-box">
            <h4>Ground Truth Image</h4>
            <img src="/static/{rel_truth_path}" alt="Ground Truth"/>
        </div>
        <div class="image-box">
            <h4>Semantic Segmentation Mask</h4>
            <img src="/static/{rel_mask_path}" alt="Mask"/>
            <div class="legend">
                <b>Legend:</b><br>
                <span style="color:black;">&#9632;</span> Background<br>
                <span style="color:gray;">&#9632;</span> Road<br>
                <span style="color:rgb(178,34,34);">&#9632;</span> Building<br>
                <span style="color:green;">&#9632;</span> Vegetation<br>
                <span style="color:blue;">&#9632;</span> Water
            </div>
        </div>
        <div class="image-box">
            <h4>Metrics Overview</h4>
            <ul>
                {metrics_html}
            </ul>
           
             
        </div>
    </div>
    <div style="text-align:center; margin-top: 20px;">
        <a href="/">&#8592; Try Another Image</a>
    </div>
</body>
</html>
""")

# =============================
# Run Server
# =============================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
