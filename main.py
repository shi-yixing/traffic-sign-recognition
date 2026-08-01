import config
from dataset import get_dataloaders
#from model import TrafficSignNet
from model_ResNet import TrafficSignNet
from train2 import train_model
from evaluate import plot_loss_curves, evaluate_test_set
import torch
import os

def main():
    print("========================================")
    print(" Traffic Sign Recognition Pipeline")
    print("========================================\n")
    print(f"[*] Hardware Check: Using device '{config.device}'\n")

    # 1. Load Data
    train_loader, val_loader = get_dataloaders()
    if train_loader is None or val_loader is None:
        return

    # 2. Initialize Model
    model = TrafficSignNet().to(config.device)

    # 3. Train Model
    if os.path.exists(config.MODEL_SAVE_PATH):
        print(f"[*] Loading model weights from '{config.MODEL_SAVE_PATH}'")
        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.device))
    else:
        print(f"[*] No model weights found at '{config.MODEL_SAVE_PATH}'. Training a new model.")
        train_losses, val_losses = train_model(model, train_loader, val_loader)
        plot_loss_curves(train_losses, val_losses)

    # 4. Final Evaluation on Test Set
    evaluate_test_set(model)

    print("[*] Pipeline finished successfully. Goodbye!")

if __name__ == "__main__":
    main()
