import numpy as np
from src.data.loader import load_images, load_labels, verify_dataset
from src.models.mlp_numpy import NeuralNetwork
from pathlib import Path


def get_accuracy(predictions, Y_true):
    # axis = 1 means one value per row
    # argmax returns the index of the max element
    pred_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(Y_true, axis=1)
    return np.mean(pred_labels == true_labels)


def train():
    # Load Data
    script_dir = Path(__file__).resolve().parent
    dataset_path = Path(script_dir / "data/raw/")
    verify_dataset(dataset_path)
    X_train = load_images(dataset_path / "train-images-idx3-ubyte.gz")
    Y_train = load_labels(dataset_path / "train-labels-idx1-ubyte.gz")

    X_test = load_images(dataset_path / "t10k-images-idx3-ubyte.gz")
    Y_test = load_labels(dataset_path / "t10k-labels-idx1-ubyte.gz")

    # Setup
    input_size = 784
    hidden_size = 128
    output_size = 10
    learning_rate = 0.1
    batch_size = 64
    max_epochs = 100

    # Hyperparameters
    patience = 3
    trigger_times = 0
    best_accuracy = 0.0

    model = NeuralNetwork(input_size, hidden_size, output_size)

    for epoch in range(max_epochs):
        # Shuffling data across epochs
        shuffled = model.rng.permutation(X_train.shape[0])
        X_train = X_train[shuffled]
        Y_train = Y_train[shuffled]

        for i in range(0, X_train.shape[0], batch_size):
            X_batch = X_train[i : i + batch_size]
            Y_batch = Y_train[i : i + batch_size]

            model.forward(X_batch)
            model.backward(Y_batch, X_batch, learning_rate)

        train_pred = model.forward(X_train, True)
        train_acc = get_accuracy(train_pred, Y_train)

        test_pred = model.forward(X_test, True)
        current_acc = get_accuracy(test_pred, Y_test)

        if current_acc > best_accuracy:
            print(
                f"    > Saving model ... (Accuracy: {current_acc*100:.2f} | Train Acc: {train_acc*100:.2f})"
            )
            model.save_model(f"mlp-mnist.npz")
            best_accuracy = current_acc
            trigger_times = 0
        else:
            trigger_times += 1
            print(
                f"   > No improvement. Patience: {trigger_times}/{patience} | Train Acc: {train_acc*100:.2f}"
            )

            if trigger_times >= patience:
                print("Early stopping triggered!")
                break

    print(
        f"Training finished. Best Test Accuracy: {best_accuracy*100:.2f}%. Total epochs: {epoch+1}"
    )


if __name__ == "__main__":
    train()
