
import numpy as np
import json
import os

class AthenaBrain:
    def __init__(self):
        np.random.seed()

        # Randomly initialized neural network
        self.weights1 = np.random.randn(3, 8) * 0.5
        self.weights2 = np.random.randn(8, 1) * 0.5

        self.bias1 = np.zeros((1, 8))
        self.bias2 = np.zeros((1, 1))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def think(self, inputs):
        hidden = self.sigmoid(np.dot(inputs, self.weights1) + self.bias1)
        output = self.sigmoid(np.dot(hidden, self.weights2) + self.bias2)
        return output

    def train(self, inputs, targets, epochs=5000, learning_rate=0.1):
        for epoch in range(epochs):
            # Forward pass
            hidden = self.sigmoid(np.dot(inputs, self.weights1) + self.bias1)
            output = self.sigmoid(np.dot(hidden, self.weights2) + self.bias2)

            # Calculate error
            error = targets - output

            # Backpropagation
            d_output = error * output * (1 - output)
            d_hidden = np.dot(d_output, self.weights2.T) * hidden * (1 - hidden)

            self.weights2 += learning_rate * np.dot(hidden.T, d_output)
            self.bias2 += learning_rate * np.sum(d_output, axis=0, keepdims=True)

            self.weights1 += learning_rate * np.dot(inputs.T, d_hidden)
            self.bias1 += learning_rate * np.sum(d_hidden, axis=0, keepdims=True)

            if epoch % 1000 == 0:
                print(f"Training epoch {epoch} | Error: {np.mean(np.abs(error)):.5f}")

        print("Training complete.")

    def save(self):
        np.savez(
            "athena_brain.npz",
            w1=self.weights1,
            w2=self.weights2,
            b1=self.bias1,
            b2=self.bias2
        )
        print("Brain saved.")

    def load(self):
        if os.path.exists("athena_brain.npz"):
            data = np.load("athena_brain.npz")
            self.weights1 = data["w1"]
            self.weights2 = data["w2"]
            self.bias1 = data["b1"]
            self.bias2 = data["b2"]
            print("Previous brain loaded.")
        else:
            print("No previous brain found. Starting fresh.")


if __name__ == "__main__":
    athena = AthenaBrain()
    athena.load()

    # Training examples
    inputs = np.array([
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1]
    ], dtype=float)

    targets = np.array([
        [0], [0], [0], [1],
        [0], [1], [1], [1]
    ], dtype=float)

    athena.train(inputs, targets)
    athena.save()

    print("\nTesting what ATHENA learned:")
    for example in inputs:
        result = athena.think(example.reshape(1, 3))
        print(f"{example} -> {result[0][0]:.4f}")
