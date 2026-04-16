import torch
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

from dataset_loader import ForestDataset
from model_unet import UNet


def main():

    # -----------------------
    # Reproducibility
    # -----------------------
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # -----------------------
    # Device
    # -----------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # -----------------------
    # Dataset
    # -----------------------
    dataset = ForestDataset("../dataset/images", "../dataset/labels")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # -----------------------
    # Dataloaders
    # -----------------------
    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0,   # Windows safe
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # -----------------------
    # Model
    # -----------------------
    model = UNet(in_channels=4)
    model = model.to(device)

    # -----------------------
    # Loss & Optimizer
    # -----------------------
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    # -----------------------
    # Training
    # -----------------------
    epochs = 30
    best_val = float("inf")

    for epoch in range(epochs):

        # ---- Training ----
        model.train()
        train_loss = 0

        for images, labels in train_loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            labels = labels.unsqueeze(1)

            preds = model(images)

            loss = criterion(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # ---- Validation ----
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for images, labels in val_loader:

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                labels = labels.unsqueeze(1)

                preds = model(images)

                loss = criterion(preds, labels)

                val_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        print(
            f"Epoch {epoch+1} | "
            f"Train Loss: {avg_train:.3f} | "
            f"Val Loss: {avg_val:.3f}"
        )

        # Save best model
        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), "best_model.pth")
            print("Saved best model")


if __name__ == "__main__":
    main()