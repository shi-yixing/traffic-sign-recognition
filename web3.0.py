import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import cv2  # Traditional Computer Vision Processing
import numpy as np  # Matrix Operations

import config
import model as simple_cnn
import model_ResNet as resnet

class_mapping = {
    0: 'Speed limit (20km/h)', 1: 'Speed limit (30km/h)', 2: 'Speed limit (50km/h)',
    3: 'Speed limit (60km/h)', 4: 'Speed limit (70km/h)', 5: 'Speed limit (80km/h)',
    6: 'End of speed limit (80km/h)', 7: 'Speed limit (100km/h)', 8: 'Speed limit (120km/h)',
    9: 'No passing', 10: 'No passing veh over 3.5 tons', 11: 'Right-of-way at intersection',
    12: 'Priority road', 13: 'Yield', 14: 'Stop', 15: 'No vehicles',
    16: 'Veh > 3.5 tons prohibited', 17: 'No entry', 18: 'General caution',
    19: 'Dangerous curve left', 20: 'Dangerous curve right', 21: 'Double curve',
    22: 'Bumpy road', 23: 'Slippery road', 24: 'Road narrows on the right',
    25: 'Road work', 26: 'Traffic signals', 27: 'Pedestrians', 28: 'Children crossing',
    29: 'Bicycles crossing', 30: 'Beware of ice/snow', 31: 'Wild animals crossing',
    32: 'End speed + passing limits', 33: 'Turn right ahead', 34: 'Turn left ahead',
    35: 'Ahead only', 36: 'Go straight or right', 37: 'Go straight or left',
    38: 'Keep right', 39: 'Keep left', 40: 'Roundabout mandatory',
    41: 'End of no passing', 42: 'End no passing veh > 3.5 tons'
}

# ==========================================
# Load Models
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_simple = simple_cnn.TrafficSignNet().to(device)
try:
    model_simple.load_state_dict(torch.load(config.SIMPLE_CNN_MODEL_PATH, map_location=device, weights_only=True))
    model_simple.eval()
except Exception:
    pass

model_res = resnet.TrafficSignNet().to(device)
try:
    model_res.load_state_dict(torch.load(config.RESNET_MODEL_PATH, map_location=device, weights_only=True))
    model_res.eval()
except Exception:
    pass

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

try:
    folder_names = sorted(
        [d for d in os.listdir(config.TRAIN_PATH) if os.path.isdir(os.path.join(config.TRAIN_PATH, d))])
except Exception:
    folder_names = [str(i) for i in range(43)]


# ==========================================
# OpenCV Automatic Traffic Sign Detection and Tracking
# ==========================================
def auto_crop_traffic_sign(pil_image):
    # Convert PIL Image to OpenCV Format (BGR)
    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    # Convert to HSV Color Space (More Robust to Lighting Changes)
    hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

    # Define Typical Red and Blue Color Thresholds for Traffic Signs
    # Red occupies two regions in HSV color space
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])

    # Blue region
    lower_blue = np.array([100, 150, 0])
    upper_blue = np.array([140, 255, 255])

    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # Merge Masks
    mask = mask_red1 | mask_red2 | mask_blue

    # Find Color Blob Contours in the Image
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Find the Largest Contour (Assume the largest red/blue object is the traffic sign)
        largest_contour = max(contours, key=cv2.contourArea)

        # Ignore Small Noisy Regions
        if cv2.contourArea(largest_contour) > 500:
            x, y, w, h = cv2.boundingRect(largest_contour)

            # Add Padding Around the Bounding Box to Avoid Cropping Out Sign Borders
            padding = int(max(w, h) * 0.2)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(cv_image.shape[1], x + w + padding)
            y2 = min(cv_image.shape[0], y + h + padding)

            # Return Cropped Image
            return pil_image.crop((x1, y1, x2, y2)), True

    # If Nothing Is Found, Return Original Image and False
    return pil_image, False


# ==========================================
# Core Prediction Logic
# ==========================================
def process_and_predict(image, model_choice, crop_x, crop_y, crop_size, flip_image, auto_track):
    if image is None:
        return None, None

    # Fix Front Camera Mirroring
    if flip_image:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)

    width, height = image.size

    # Decide Whether to Use Automatic Tracking or Manual Slider Selection
    if auto_track:
        cropped_image, found = auto_crop_traffic_sign(image)
        # If No Traffic Sign Is Found, Fall Back to Center Crop
        if not found:
            min_dim = min(width, height)
            cropped_image = image.crop(
                ((width - min_dim) // 2, (height - min_dim) // 2, (width + min_dim) // 2, (height + min_dim) // 2))
    else:
        # Manual Slider-Based Cropping Logic
        box_dimension = int(min(width, height) * (crop_size / 100.0))
        if box_dimension < 10: box_dimension = 10

        cx = int(width * (crop_x / 100.0))
        cy = int(height * (crop_y / 100.0))

        left = max(0, cx - box_dimension // 2)
        top = max(0, cy - box_dimension // 2)
        right = min(width, cx + box_dimension // 2)
        bottom = min(height, cy + box_dimension // 2)

        cropped_image = image.crop((left, top, right, bottom))

    # Model Inference
    input_tensor = transform(cropped_image).unsqueeze(0).to(device)
    active_model = model_res if model_choice == "ResNet" else model_simple

    with torch.no_grad():
        outputs = active_model(input_tensor)
        probabilities = F.softmax(outputs[0], dim=0)

    top3_prob, top3_idx = torch.topk(probabilities, 3)
    result_dict = {}
    for i in range(top3_prob.size(0)):
        model_idx = top3_idx[i].item()
        try:
            real_class_id = int(folder_names[model_idx])
            class_name = class_mapping[real_class_id]
        except:
            class_name = f"Class ID {model_idx}"
        result_dict[class_name] = top3_prob[i].item()

    return cropped_image, result_dict


# ==========================================
# User Interface Layout
# ==========================================
with gr.Blocks() as interface:
    gr.Markdown("# Autonomous Driving: Smart Traffic Sign Recognition")
    gr.Markdown(
        "This system uses a **Hybrid Architecture**: OpenCV for automatic Region of Interest (ROI) extraction + Deep ResNet for Classification.")

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="1. Input Source (Webcam / Upload)")

            with gr.Row():
                flip_checkbox = gr.Checkbox(label="Fix Front Camera Mirroring", value=False)

                auto_track = gr.Checkbox(label="Enable OpenCV Smart Traffic Sign Detection", value=True)

            model_choice = gr.Radio(choices=["Simple CNN", "ResNet"], value="ResNet", label="2. Model Selection")

            with gr.Group():
                gr.Markdown("### Manual Targeting (Available When Automatic Detection Is Disabled)")
                crop_x = gr.Slider(minimum=0, maximum=100, value=50, step=1, label="X-Axis Position")
                crop_y = gr.Slider(minimum=0, maximum=100, value=50, step=1, label="Y-Axis Position")
                crop_size = gr.Slider(minimum=10, maximum=100, value=60, step=1, label="Zoom Box Size")

        with gr.Column(scale=1):
            img_cropped = gr.Image(type="pil", label="Auto-Cropped ROI (Clean Image Sent to Neural Network)")
            predictions = gr.Label(num_top_classes=3, label="Neural Network Confidence")

    # Event Bindings
    inputs_list = [img_input, model_choice, crop_x, crop_y, crop_size, flip_checkbox, auto_track]
    outputs_list = [img_cropped, predictions]

    img_input.change(process_and_predict, inputs=inputs_list, outputs=outputs_list)
    model_choice.change(process_and_predict, inputs=inputs_list, outputs=outputs_list)
    crop_x.change(process_and_predict, inputs=inputs_list, outputs=outputs_list)
    crop_y.change(process_and_predict, inputs=inputs_list, outputs=outputs_list)
    crop_size.change(process_and_predict, inputs=inputs_list, outputs=outputs_list)
    flip_checkbox.change(process_and_predict, inputs=inputs_list, outputs=outputs_list)
    auto_track.change(process_and_predict, inputs=inputs_list, outputs=outputs_list)

if __name__ == "__main__":
    print("\n[*] Starting Hybrid AI Web UI...")
    interface.launch(share=False)
