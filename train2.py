import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import config


def train_model(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=2,
        factor=0.5
    )

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    early_stop_patience = 7
    epochs_no_improve = 0

    print("[*] Starting Training Phase...")
    for epoch in range(config.EPOCHS):
        model.train()
        running_loss = 0.0
        train_loop = tqdm(train_loader, total=len(train_loader), leave=False)

        for inputs, labels in train_loop:
            inputs, labels = inputs.to(config.device), labels.to(config.device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_loop.set_description(f"Epoch [{epoch + 1}/{config.EPOCHS}]")
            train_loop.set_postfix(loss=loss.item())

        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(config.device), labels.to(config.device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        val_accuracy = 100 * correct / total

        scheduler.step(avg_val_loss)

        print(
            f"Epoch [{epoch + 1}/{config.EPOCHS}] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        if avg_val_loss < best_val_loss:
            print(
                f"   New best validation loss achieved "
                f"({best_val_loss:.4f} -> {avg_val_loss:.4f}). "
                "Saving best model weights..."
            )
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(
                "   Validation loss did not improve. "
                f"Consecutive non-improving epochs: "
                f"{epochs_no_improve}/{early_stop_patience}"
            )

        if epochs_no_improve >= early_stop_patience:
            print("\nEarly stopping triggered.")
            print(
                f"Validation performance has not improved for "
                f"{early_stop_patience} consecutive epochs."
            )
            break

    print(f"\n[*] Training Complete. Best model saved to '{config.MODEL_SAVE_PATH}'")
    return train_losses, val_losses
