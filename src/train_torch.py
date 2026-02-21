import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os


from src.data.loader import MNISTDataset, verify_dataset
from src.models.mlp_torch import NeuralNetwork


def train():
    # 1. Setup Environment
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    num_workers = os.cpu_count() // 2

    # 2. Hyperparameters
    batch_size = 64
    learning_rate = 0.001  # Adam perfroms better with smaller learning rate
    max_epochs = 100
    patience = 3  # For early stopping

    # 3. Load Data
    verify_dataset()
    train_dataset = MNISTDataset(
        "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"
    )
    test_dataset = MNISTDataset(
        "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"
    )

    train_loader = DataLoader(train_dataset, batch_size, True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size, False, num_workers=num_workers)

    # 4. Initialize Model, Loss and Optimizer
    model = NeuralNetwork(784, 128, 10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), learning_rate)

    # 5. Training Loop
    trigger_times = 0
    best_accuracy = 0.0

    print("----- Training Model -----")
    for epoch in range(max_epochs):
        model.train()
        train_accuracy = 0.0

        for _, (images, labels) in enumerate(train_loader):
            # Move data to GPU if available
            images = images.to(device)
            labels = labels.to(device)

            # A. Forward Pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # B. Backward Pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, dim=1)
            train_accuracy = (predicted == labels).sum().item() / labels.size(0)

        # 6. Early Stopping
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():  # Disable gradient calculation for speed
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)

                # Get predictions
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        curr_accuracy = correct / total

        if curr_accuracy > best_accuracy:
            print(
                f"    > Saving model ... (Accuracy: {curr_accuracy*100:.2f} | Train Acc: {train_accuracy*100:.2f})"
            )
            best_accuracy = curr_accuracy
            torch.save(model.state_dict(), "torch-mnist.pt")
            trigger_times = 0
        else:
            trigger_times += 1
            print(
                f"    > No improvement. Patience: {trigger_times}/{patience} | Train Acc: {train_accuracy*100:.2f}"
            )
            if trigger_times >= patience:
                print("    > Early stopping triggered!")
                break

    print(
        f"\nFinal Test Accuracy: {100 * correct / total:.2f}% | Total Epochs: {epoch+1}"
    )


if __name__ == "__main__":
    train()
