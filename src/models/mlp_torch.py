import torch.nn as nn


class NeuralNetwork(nn.Module):
    def __init__(self, input_size=784, hidden_size=128, num_classes=10):
        super().__init__()

        # Layer 1: 784 inputs -> 128 hidden
        # PyTorch initializes weights automatically using Kaiming (He) uniform init
        self.fc1 = nn.Linear(input_size, hidden_size)

        # Layer 2: 128 hidden -> 10 outputs
        self.fc2 = nn.Linear(hidden_size, num_classes)

        # Configure Non-linear activation
        # Using ReLU here
        self.activation = nn.ReLU()

    def forward(self, x):
        # Pass through Layer 1 ( x = w.x + b )
        x = self.fc1(x)

        # Apply activation
        x = self.activation(x)

        # Pass through Layer 2
        final_output = self.fc2(x)

        return final_output
