import torch
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import config
from dataset import transform


def plot_loss_curves(train_losses, val_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(config.LOSS_CURVE_PATH)
    print(f"[*] Loss curve saved as '{config.LOSS_CURVE_PATH}'")


def evaluate_test_set(model):
    print("\n[*] Starting Final Evaluation on Test Set...")
    try:
        # 1. Create the Correct Category Mapping Table (Label Mapping Fix)
        # Retrieve the names of all subfolders in the “Train” folder and sort them in the same alphabetical order as in PyTorch.
        folder_names = sorted(
            [d for d in os.listdir(config.TRAIN_PATH) if os.path.isdir(os.path.join(config.TRAIN_PATH, d))])

        test_df = pd.read_csv(config.TEST_CSV_PATH)
        model.eval()
        test_correct = 0
        test_total = 0

        test_loop = tqdm(test_df.iterrows(), total=len(test_df), desc="Testing")

        with torch.no_grad():
            for index, row in test_loop:
                img_path = os.path.join(config.BASE_PATH, row['Path'])
                actual_label = row['ClassId']

                try:
                    image = Image.open(img_path).convert('RGB')
                    input_tensor = transform(image).unsqueeze(0).to(config.device)

                    outputs = model(input_tensor)
                    _, predicted_idx = torch.max(outputs.data, 1)  # This outputs indices from 0 to 42

                    # 2.Convert the index back to the actual numeric folder names
                    predicted_label = int(folder_names[predicted_idx.item()])

                    test_total += 1
                    if predicted_label == actual_label:
                        test_correct += 1
                except Exception:
                    continue  # Skip corrupted images

        if test_total > 0:
            final_test_acc = 100 * test_correct / test_total
            print(f"\n[*] Final Test Results:")
            print(f"    - Total Test Samples Evaluated: {test_total}")
            print(f"    - Correct Predictions: {test_correct}")
            print(f"    - FINAL TEST ACCURACY: {final_test_acc:.2f}%\n")
        else:
            print("\n[!] No valid test samples found.")

    except FileNotFoundError:
        print(f"\n[!] Error: Cannot find Test.csv at {config.TEST_CSV_PATH}")
        print("[!] Test evaluation skipped.")
