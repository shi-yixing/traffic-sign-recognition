import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
import matplotlib.pyplot as plt
import random
import os

# Import custom modules
import config
from dataset import transform
from model import TrafficSignNet


def get_small_dataset():
    """Create a 10% subset of the training data for fast experimentation."""
    print("[*] Loading full dataset...")
    full_dataset = datasets.ImageFolder(root=config.TRAIN_PATH, transform=transform)

    subset_size = int(0.1 * len(full_dataset))
    indices = random.sample(range(len(full_dataset)), subset_size)
    small_dataset = Subset(full_dataset, indices)

    train_size = int(0.8 * len(small_dataset))
    val_size = len(small_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(small_dataset, [train_size, val_size])

    print(f"[*] Created subset: {train_size} training samples, {val_size} validation samples.")
    return train_subset, val_subset


def run_experiment(train_subset, val_subset, batch_size, learning_rate, dropout_rate, epochs=5):
    """Run a single training loop for a specific hyperparameter combination."""
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    # Initialize model with specific dropout rate
    model = TrafficSignNet(dropout_rate=dropout_rate).to(config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_val_acc = 0.0

    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(config.device), labels.to(config.device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(config.device), labels.to(config.device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = 100 * correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc

    return best_val_acc


def plot_results(results_dict, title, xlabel, filename):
    """Generate and save bar charts for the report."""
    names = list(results_dict.keys())
    values = list(results_dict.values())

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, values, color=['#4C72B0', '#55A868', '#C44E52', '#8172B2'])
    plt.title(title)
    plt.ylabel('Validation Accuracy (%)')
    plt.xlabel(xlabel)
    plt.ylim(0, max(values) + 15)  # Leave space for text

    # Add accuracy numbers on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 1, f'{yval:.1f}%', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(filename)
    print(f"[*] Chart saved as '{filename}'")


def main():
    print("==================================================")
    print(" Hyperparameter Grid Search (Report Generation)")
    print("==================================================\n")

    train_subset, val_subset = get_small_dataset()
    SEARCH_EPOCHS = 5

    # ---------------------------------------------------------
    # Experiment 1: Learning Rate & Batch Size
    # ---------------------------------------------------------
    print("\n>>> Phase 1: Tuning Learning Rate & Batch Size (Fixed Dropout=0.5)")
    lrs = [0.01, 0.001]
    bss = [32, 64]
    exp1_results = {}

    for bs in bss:
        for lr in lrs:
            print(f"    Testing BS={bs}, LR={lr} ...", end=" ", flush=True)
            acc = run_experiment(train_subset, val_subset, batch_size=bs, learning_rate=lr, dropout_rate=0.5,
                                 epochs=SEARCH_EPOCHS)
            exp1_results[f"BS:{bs}\nLR:{lr}"] = acc
            print(f"Max Val Acc: {acc:.2f}%")

    plot_results(exp1_results, 'Experiment 1: Batch Size & Learning Rate', 'Combinations', 'exp1_lr_bs.png')

    # Assuming LR=0.001 and BS=64 perform the best
    BEST_LR = 0.001
    BEST_BS = 32

    # ---------------------------------------------------------
    # Experiment 2: Dropout Rate
    # ---------------------------------------------------------
    print(f"\n>>> Phase 2: Tuning Dropout Rate (Fixed LR={BEST_LR}, BS={BEST_BS})")
    dropouts = [0.0, 0.3, 0.5, 0.7]
    exp2_results = {}

    for drop in dropouts:
        print(f"    Testing Dropout={drop} ...", end=" ", flush=True)
        acc = run_experiment(train_subset, val_subset, batch_size=BEST_BS, learning_rate=BEST_LR, dropout_rate=drop,
                             epochs=SEARCH_EPOCHS)
        exp2_results[f"Drop:{drop}"] = acc
        print(f"Max Val Acc: {acc:.2f}%")

    plot_results(exp2_results, 'Experiment 2: Dropout Rate Regularization', 'Dropout Rate', 'exp2_dropout.png')

    print("\n[*] All experiments completed successfully!")
    print("[*] You can now include 'exp1_lr_bs.png' and 'exp2_dropout.png' in your report.")


if __name__ == "__main__":
    main()