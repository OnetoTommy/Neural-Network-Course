"""
Lab 1 - Task 1: Develop a Multilayer (Deep) Neural Network

Binary classifier with the architecture:
    (10/ReLU) - (8/ReLU)^2 - (4/ReLU) - (1/Sigmoid)

    layer 1: 10 neurons, ReLU
    layer 2:  8 neurons, ReLU
    layer 3:  8 neurons, ReLU
    layer 4:  4 neurons, ReLU
    layer 5:  1 neuron,  Sigmoid (output = probability of class 1)

Implemented from scratch with NumPy:
- forward propagation
- binary cross-entropy loss
- backpropagation
- mini-batch gradient descent

The network is trained on the apples-vs-oranges training set from lab1_dataset.py (Task 2).
"""

import numpy as np

from lab1_dataset import CLASS_NAMES, FEATURE_NAMES, StandardScaler, make_fruit_dataset, train_test_split


class Activation:
    """Activation functions used by the network."""

    @staticmethod
    def relu(z):
        return np.maximum(0.0, z)

    @staticmethod
    def relu_derivative(z):
        return (z > 0).astype(float)

    @staticmethod
    def sigmoid(z):
        # Clip to avoid overflow in exp for large negative values.
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class DenseLayer:
    """Fully connected layer: Z = A_prev @ W + b, A = activation(Z)."""

    def __init__(self, n_inputs, n_neurons, activation, rng):
        if activation not in ("relu", "sigmoid"):
            raise ValueError("activation must be 'relu' or 'sigmoid'.")
        # He initialization for ReLU, Xavier for Sigmoid.
        scale = np.sqrt(2.0 / n_inputs) if activation == "relu" else np.sqrt(1.0 / n_inputs)
        self.W = rng.normal(0.0, scale, (n_inputs, n_neurons))
        self.b = np.zeros((1, n_neurons))
        self.activation = activation

    def forward(self, a_prev):
        self.a_prev = a_prev
        self.z = a_prev @ self.W + self.b
        if self.activation == "relu":
            self.a = Activation.relu(self.z)
        else:
            self.a = Activation.sigmoid(self.z)
        return self.a

    def backward(self, da=None, dz=None):
        """Return dL/dA_prev. Pass dz directly for the sigmoid output layer."""
        if dz is None:
            dz = da * Activation.relu_derivative(self.z)
        m = self.a_prev.shape[0]
        self.dW = self.a_prev.T @ dz / m
        self.db = np.sum(dz, axis=0, keepdims=True) / m
        return dz @ self.W.T

    def update(self, learning_rate):
        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db


class DeepNeuralNetwork:
    """Deep network for binary classification: (10/ReLU)-(8/ReLU)^2-(4/ReLU)-(1/Sigmoid)."""

    HIDDEN_LAYERS = [10, 8, 8, 4]

    def __init__(self, n_features, seed=1):
        rng = np.random.default_rng(seed)
        sizes = [n_features] + self.HIDDEN_LAYERS
        self.layers = [
            DenseLayer(sizes[i], sizes[i + 1], "relu", rng) for i in range(len(self.HIDDEN_LAYERS))
        ]
        self.layers.append(DenseLayer(sizes[-1], 1, "sigmoid", rng))

    def forward(self, X):
        a = X
        for layer in self.layers:
            a = layer.forward(a)
        return a

    @staticmethod
    def binary_cross_entropy(y_hat, y):
        eps = 1e-12
        y_hat = np.clip(y_hat, eps, 1.0 - eps)
        return -np.mean(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat))

    def backward(self, y_hat, y):
        # For sigmoid + binary cross-entropy, dL/dZ of the output layer simplifies to (y_hat - y).
        da = self.layers[-1].backward(dz=y_hat - y)
        for layer in reversed(self.layers[:-1]):
            da = layer.backward(da=da)

    def update(self, learning_rate):
        for layer in self.layers:
            layer.update(learning_rate)

    def fit(self, X, y, epochs=300, learning_rate=0.05, batch_size=32, seed=0, verbose=True):
        rng = np.random.default_rng(seed)
        history = []
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                batch = order[start:start + batch_size]
                y_hat = self.forward(X[batch])
                self.backward(y_hat, y[batch])
                self.update(learning_rate)

            loss = self.binary_cross_entropy(self.forward(X), y)
            history.append(loss)
            if verbose and (epoch == 1 or epoch % 50 == 0):
                print(f"epoch {epoch:4d}  loss {loss:.4f}  train accuracy {self.accuracy(X, y):.4f}")
        return history

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))

    def summary(self, n_features):
        print("Model: (10/ReLU) - (8/ReLU)^2 - (4/ReLU) - (1/Sigmoid)")
        print(f"{'layer':<8}{'shape':<12}{'activation':<12}{'params':>8}")
        total = 0
        for i, layer in enumerate(self.layers, start=1):
            params = layer.W.size + layer.b.size
            total += params
            shape = f"{layer.W.shape[0]} -> {layer.W.shape[1]}"
            print(f"{i:<8}{shape:<12}{layer.activation:<12}{params:>8}")
        print(f"input features: {n_features}, total trainable parameters: {total}\n")


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = y_true.ravel(), y_pred.ravel()
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    return tn, fp, fn, tp


if __name__ == "__main__":
    # Task 2: build the training set.
    X, y = make_fruit_dataset(n_samples=1000, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.2)
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    # Task 1: build and train the deep network.
    model = DeepNeuralNetwork(n_features=X_train.shape[1])
    model.summary(X_train.shape[1])
    model.fit(X_train_s, y_train, epochs=300, learning_rate=0.05, batch_size=32)

    print(f"\nTrain accuracy: {model.accuracy(X_train_s, y_train):.4f}")
    print(f"Test accuracy:  {model.accuracy(X_test_s, y_test):.4f}")
    tn, fp, fn, tp = confusion_matrix(y_test, model.predict(X_test_s))
    print("\nTest confusion matrix (rows = actual, columns = predicted):")
    print(f"{'':<10}{'apple':>8}{'orange':>8}")
    print(f"{'apple':<10}{tn:>8}{fp:>8}")
    print(f"{'orange':<10}{fn:>8}{tp:>8}")

    # Classify a few new fruits that were not in the dataset.
    new_fruits = np.array([
        [165.0, 7.2, 12.0, 0.15, 13.0],   # red, smooth -> apple
        [200.0, 8.0, 31.0, 0.60, 10.5],   # orange hue, dimpled -> orange
        [180.0, 7.5, 95.0, 0.18, 11.5],   # green, smooth (Granny Smith) -> apple
        [175.0, 7.6, 40.0, 0.35, 12.0],   # ambiguous: yellow-orange, medium texture
    ])
    probs = model.predict_proba(scaler.transform(new_fruits)).ravel()
    print("\nPredictions for new fruits:")
    for features, p in zip(new_fruits, probs):
        label = CLASS_NAMES[int(p >= 0.5)]
        values = ", ".join(f"{name}={v:g}" for name, v in zip(FEATURE_NAMES, features))
        print(f"  {values} -> P(orange) = {p:.3f} -> {label}")
