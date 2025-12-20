from pathlib import Path
import requests
import gzip
import struct
import numpy as np

import torch
from torch.utils.data import Dataset


class MNISTDataset(Dataset):
    def __init__(self, image_file, label_file):
        script_dir = Path(__file__).resolve().parent
        dataset_path = Path(script_dir / "data/raw/")
        verify_dataset(dataset_path)

        self.X = load_images(dataset_path / image_file)
        self.Y = load_labels(dataset_path / label_file)

        # Convert to PyTorch Tensors
        self.X = torch.tensor(self.X, torch.float32)
        self.Y = torch.tensor(self.Y, torch.long)

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, index):
        return self.X[index], self.Y[index]


def verify_dataset(dataset_path: Path):
    download_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    required_files = [
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
    ]
    missing_files = []

    print("----- Verifying dataset files -----")
    if not dataset_path.is_dir():
        print("Dataset not found.\n")
        dataset_path.mkdir(parents=True, exist_ok=True)
        print("Downloading files ...")
        missing_files = required_files
    else:
        missing_files = list(
            filter(lambda p: not (dataset_path / p).is_file(), required_files)
        )
        print(
            "❎ Some files missing.\n\nDownloading missing files ..."
            if len(missing_files) > 0
            else "✅ All files exist."
        )

    for i, f in enumerate(missing_files):
        url = download_url + f
        r = requests.get(url)
        with open(dataset_path / f, "wb") as dest_file:
            dest_file.write(r.content)
        print(f"[{i+1}] {f} ✅")

    print()


def load_images(file_path: Path):
    with gzip.open(file_path, "rb") as f:
        header_data = f.read(16)  # First 16 bytes of MNIST is header data

        # The header is serialized in Big Endian and needs proper unpacking
        # Here we are using Python struct to do it
        # > Means Big Indian and 4 I's to say there are 4 integers
        _, num_images, rows, cols = struct.unpack(">IIII", header_data)

        buffer = f.read()  # Read rest of the data
        data = np.frombuffer(
            buffer, np.uint8
        )  # uint8 ranges from 0-255 perfect for pixel values
        data = data.reshape(
            num_images, rows * cols
        )  # Converting to flat vector of N x 784
        data = data / 255.0  # Normalizing pixel values between 0 and 1
        return data


def load_labels(file_path: Path):
    with gzip.open(file_path, "rb") as f:
        header_data = f.read(8)  # Only magic and num of items
        _, num_items = struct.unpack(">II", header_data)

        data = np.frombuffer(f.read(), np.uint8)
        data = data.reshape(num_items)

        return one_hot_encoder(data, 10)


def one_hot_encoder(y, feature_size):
    # y is a vector of integers (e.g., [5, 0, 4])
    # np.eye(10) creates an identity matrix
    # [y] selects the rows corresponding to the labels
    return np.eye(feature_size)[y]
