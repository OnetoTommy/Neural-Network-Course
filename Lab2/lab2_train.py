"""
Lab 2 - Task 1: Train the Multilayer Neural Network

Trains the deep network developed in Lab 1
    (10/ReLU) - (8/ReLU)^2 - (4/ReLU) - (1/Sigmoid)
on the apples-vs-oranges training set developed in Lab 1
(Lab1/fruit_train.csv, evaluated on Lab1/fruit_test.csv).

Training: mini-batch gradient descent on binary cross-entropy loss.
After every epoch the loss and accuracy on both sets are recorded.

Result snapshots written to Lab2/results/:
    training_log.txt      - full console output of the run
    loss_curve.png        - training / test loss per epoch
    accuracy_curve.png    - training / test accuracy per epoch
    confusion_matrix.png  - test-set confusion matrix
    metrics.json          - final metrics and hyperparameters
    model_weights.npz     - trained weights and biases of all 5 layers
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB2_DIR = Path(__file__).resolve().parent
LAB1_DIR = LAB2_DIR.parent / "Lab1"
RESULTS_DIR = LAB2_DIR / "results"
sys.path.insert(0, str(LAB1_DIR))

from lab1_dataset import CLASS_NAMES, FEATURE_NAMES, StandardScaler  # noqa: E402
from lab1_deep_nn import DeepNeuralNetwork, confusion_matrix  # noqa: E402

# Hyperparameters
EPOCHS = 300
LEARNING_RATE = 0.05
BATCH_SIZE = 32
MODEL_SEED = 1
SHUFFLE_SEED = 0

# Chart colors (categorical slots 1 and 2; both lines are direct-labeled)
TRAIN_COLOR = "#2a78d6"
TEST_COLOR = "#eb6834"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"
SURFACE = "#fcfcfb"


class Logger:
    """Print to the console and keep a copy for training_log.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)

    def save(self, path):
        path.write_text("\n".join(self.lines) + "\n")


def load_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(row[name]) for name in FEATURE_NAMES] for row in rows])
    y = np.array([[int(row["label"])] for row in rows])
    return X, y


def train(model, X_train, y_train, X_test, y_test, log):
    rng = np.random.default_rng(SHUFFLE_SEED)
    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(X_train))
        for start in range(0, len(X_train), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            y_hat = model.forward(X_train[batch])
            model.backward(y_hat, y_train[batch])
            model.update(LEARNING_RATE)

        history["train_loss"].append(model.binary_cross_entropy(model.forward(X_train), y_train))
        history["test_loss"].append(model.binary_cross_entropy(model.forward(X_test), y_test))
        history["train_acc"].append(model.accuracy(X_train, y_train))
        history["test_acc"].append(model.accuracy(X_test, y_test))

        if epoch == 1 or epoch % 25 == 0:
            log(
                f"epoch {epoch:4d} | train loss {history['train_loss'][-1]:.4f}"
                f"  acc {history['train_acc'][-1]:.4f}"
                f" | test loss {history['test_loss'][-1]:.4f}"
                f"  acc {history['test_acc'][-1]:.4f}"
            )
    return history


def style_axes(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=13, pad=12)
    ax.set_xlabel("Epoch", color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY)


def plot_curves(history, train_key, test_key, title, ylabel, path, value_format):
    epochs = np.arange(1, len(history[train_key]) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    style_axes(ax, title, ylabel)

    for key, color, name in ((train_key, TRAIN_COLOR, "Training"), (test_key, TEST_COLOR, "Test")):
        values = history[key]
        ax.plot(epochs, values, color=color, linewidth=2, label=name)
        ax.annotate(
            f"{name} {value_format.format(values[-1])}",
            xy=(epochs[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
            va="center", color=TEXT_PRIMARY, fontsize=10,
        )

    ax.set_xlim(1, epochs[-1] * 1.18)
    ax.set_xticks(np.arange(0, epochs[-1] + 1, 50))
    ax.legend(frameon=False, loc="best", labelcolor=TEXT_SECONDARY)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion_matrix(counts, accuracy, path):
    names = [CLASS_NAMES[0], CLASS_NAMES[1]]
    fig, ax = plt.subplots(figsize=(5, 4.5), facecolor=SURFACE)
    image = ax.imshow(counts, cmap="Blues", vmin=0, vmax=counts.max())

    for i in range(2):
        for j in range(2):
            dark_cell = counts[i, j] > counts.max() / 2
            ax.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if dark_cell else TEXT_PRIMARY)

    ax.set_xticks([0, 1], labels=names)
    ax.set_yticks([0, 1], labels=names)
    ax.set_xlabel("Predicted", color=TEXT_SECONDARY)
    ax.set_ylabel("Actual", color=TEXT_SECONDARY)
    ax.set_title(f"Test-set confusion matrix (accuracy {accuracy:.1%})",
                 loc="left", color=TEXT_PRIMARY, fontsize=12, pad=12)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    log = Logger()

    # Training set developed in Lab 1
    X_train, y_train = load_csv(LAB1_DIR / "fruit_train.csv")
    X_test, y_test = load_csv(LAB1_DIR / "fruit_test.csv")
    log("Lab 2 - Training the multilayer neural network from Lab 1")
    log(f"Training set: {len(X_train)} fruits ({int(y_train.sum())} oranges, "
        f"{len(y_train) - int(y_train.sum())} apples)")
    log(f"Test set:     {len(X_test)} fruits")
    log(f"Features:     {', '.join(FEATURE_NAMES)}\n")

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    # Network developed in Lab 1
    model = DeepNeuralNetwork(n_features=X_train.shape[1], seed=MODEL_SEED)
    log("Model: (10/ReLU) - (8/ReLU)^2 - (4/ReLU) - (1/Sigmoid)")
    for i, layer in enumerate(model.layers, start=1):
        log(f"  layer {i}: {layer.W.shape[0]:>2} -> {layer.W.shape[1]:>2}  {layer.activation}")
    n_params = sum(layer.W.size + layer.b.size for layer in model.layers)
    log(f"  trainable parameters: {n_params}")
    log(f"Hyperparameters: epochs={EPOCHS}, learning_rate={LEARNING_RATE}, "
        f"batch_size={BATCH_SIZE}, loss=binary cross-entropy\n")

    initial_acc = model.accuracy(X_test_s, y_test)
    log(f"Test accuracy before training: {initial_acc:.4f}\n")

    history = train(model, X_train_s, y_train, X_test_s, y_test, log)

    train_acc = model.accuracy(X_train_s, y_train)
    test_acc = model.accuracy(X_test_s, y_test)
    tn, fp, fn, tp = confusion_matrix(y_test, model.predict(X_test_s))
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)

    log("\nFinal results")
    log(f"  training loss {history['train_loss'][-1]:.4f}, accuracy {train_acc:.4f}")
    log(f"  test loss     {history['test_loss'][-1]:.4f}, accuracy {test_acc:.4f}")
    log(f"  test precision {precision:.4f}, recall {recall:.4f}, F1 {f1:.4f} (orange = positive class)")
    log("\nTest confusion matrix (rows = actual, columns = predicted)")
    log(f"  {'':<8}{'apple':>8}{'orange':>8}")
    log(f"  {'apple':<8}{tn:>8}{fp:>8}")
    log(f"  {'orange':<8}{fn:>8}{tp:>8}")

    # Save result snapshots
    plot_curves(history, "train_loss", "test_loss", "Binary cross-entropy loss",
                "Loss", RESULTS_DIR / "loss_curve.png", "{:.3f}")
    plot_curves(history, "train_acc", "test_acc", "Classification accuracy",
                "Accuracy", RESULTS_DIR / "accuracy_curve.png", "{:.1%}")
    plot_confusion_matrix(np.array([[tn, fp], [fn, tp]]), test_acc, RESULTS_DIR / "confusion_matrix.png")

    weights = {}
    for i, layer in enumerate(model.layers, start=1):
        weights[f"W{i}"], weights[f"b{i}"] = layer.W, layer.b
    np.savez(RESULTS_DIR / "model_weights.npz", **weights,
             scaler_mean=scaler.mean, scaler_std=scaler.std)

    metrics = {
        "architecture": "(10/ReLU)-(8/ReLU)^2-(4/ReLU)-(1/Sigmoid)",
        "trainable_parameters": int(n_params),
        "hyperparameters": {"epochs": EPOCHS, "learning_rate": LEARNING_RATE,
                            "batch_size": BATCH_SIZE, "optimizer": "mini-batch gradient descent",
                            "loss": "binary cross-entropy"},
        "test_accuracy_before_training": round(initial_acc, 4),
        "train_loss": round(float(history["train_loss"][-1]), 4),
        "test_loss": round(float(history["test_loss"][-1]), 4),
        "train_accuracy": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_precision": round(float(precision), 4),
        "test_recall": round(float(recall), 4),
        "test_f1": round(float(f1), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    log(f"\nResult snapshots saved to {RESULTS_DIR.relative_to(LAB2_DIR.parent)}/")
    log.save(RESULTS_DIR / "training_log.txt")


if __name__ == "__main__":
    main()
