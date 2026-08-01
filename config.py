import torch
import os

# ==========================================
# Hyperparameters
# ==========================================
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
NUM_CLASSES = 43


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_PATH = os.getenv("GTSRB_DATA_DIR", os.path.join(PROJECT_ROOT, "data", "GTSRB"))

TRAIN_PATH = os.path.join(BASE_PATH, 'Train')
TEST_CSV_PATH = os.path.join(BASE_PATH, 'Test.csv')
SIMPLE_CNN_MODEL_PATH = '(simple_CNN2)traffic_sign_model.pth'
RESNET_MODEL_PATH = '(ResNet2)traffic_sign_model.pth'
MODEL_SAVE_PATH = os.getenv("MODEL_SAVE_PATH", RESNET_MODEL_PATH)
LOSS_CURVE_PATH = os.getenv("LOSS_CURVE_PATH", '(ResNet2)loss_curve.png')

# ==========================================
# Hardware Configuration
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
