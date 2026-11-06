"""
Lab 3 - Task 1: Tune the Trained Multilayer Neural Network

Tunes the network trained in Lab 2
    (10/ReLU) - (8/ReLU)^2 - (4/ReLU) - (1/Sigmoid)
by optimizing its training hyperparameters:
    learning rate, mini-batch size, L2 regularization strength
    and number of training epochs.

Method:
    1. Grid search over learning rate x batch size x L2 strength.
    2. Every configuration is scored by 5-fold cross-validation on the
       training set (Lab1/fruit_train.csv). The validation loss curves of
       the 5 folds are averaged, and the epoch count is the minimum of the
       averaged curve. The configuration with the lowest mean validation
       loss wins.
    3. The Lab 2 hyperparameters (300 epochs) are scored on the same folds
       as a baseline.
    4. The best configuration is retrained on the full training set for
       the chosen number of epochs, then evaluated once on
       the held-out test set (Lab1/fruit_test.csv). The test set is never
       used to choose hyperparameters.
    5. Baseline and tuned models are each trained with 5 initialization
       seeds to check that the improvement is not luck of one seed.

Result snapshots written to Lab3/results/:
    tuning_log.txt         - full console output of the run
    grid_search.csv        - CV score of every configuration
    cv_heatmap.png         - CV accuracy over learning rate x L2 (best batch size)
    sensitivity.png        - CV loss when one hyperparameter changes at a time
    loss_curve.png         - training / test loss of the tuned model
    accuracy_curve.png     - training / test accuracy of the tuned model
    confusion_matrix.png   - test-set confusion matrix of the tuned model
    metrics.json           - best hyperparameters, baseline vs tuned metrics
    model_weights.npz      - tuned weights and biases of all 5 layers
"""

import csv
import itertools
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB3_DIR = Path(__file__).resolve().parent
LAB1_DIR = LAB3_DIR.parent / "Lab1"
LAB2_DIR = LAB3_DIR.parent / "Lab2"
RESULTS_DIR = LAB3_DIR / "results"
sys.path.insert(0, str(LAB1_DIR))
sys.path.insert(0, str(LAB2_DIR))

from lab1_dataset import StandardScaler  # noqa: E402
from lab1_deep_nn import DeepNeuralNetwork, confusion_matrix  # noqa: E402
from lab2_train import (  # noqa: E402
    GRID_COLOR, SURFACE, TEST_COLOR, TEXT_PRIMARY, TEXT_SECONDARY, TRAIN_COLOR,
    Logger, load_csv, plot_confusion_matrix, plot_curves, style_axes,
)

# Search space
LEARNING_RATES = [0.01, 0.03, 0.1, 0.3, 0.6]
BATCH_SIZES = [16, 32, 64, 128]
L2_STRENGTHS = [0.0, 1e-4, 1e-3, 1e-2, 3e-2]

# Lab 2 hyperparameters (baseline)
BASELINE = {"learning_rate": 0.05, "batch_size": 32, "l2": 0.0, "epochs": 300}

# Cross-validation and epoch selection
N_FOLDS = 5
MAX_EPOCHS = 200
CV_SEED = 0
MODEL_SEED = 1
SHUFFLE_SEED = 0
ROBUSTNESS_SEEDS = [1, 2, 3, 4, 5]


class RegularizedNetwork(DeepNeuralNetwork):
    """Lab 1 network with L2 weight decay added to the gradient-descent update."""

    def __init__(self, n_features, l2=0.0, seed=1):
        super().__init__(n_features, seed=seed)
        self.l2 = l2

    def update(self, learning_rate):
        for layer in self.layers:
            layer.W -= learning_rate * (layer.dW + self.l2 * layer.W)
            layer.b -= learning_rate * layer.db


def train(model, X, y, learning_rate, batch_size, epochs, X_val=None, y_val=None, track_train=True):
    """Mini-batch gradient descent. With X_val given, record the validation loss and
    accuracy after every epoch (and the training ones when track_train is set)."""
    rng = np.random.default_rng(SHUFFLE_SEED)
    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            batch = order[start:start + batch_size]
            y_hat = model.forward(X[batch])
            model.backward(y_hat, y[batch])
            model.update(learning_rate)

        if X_val is None:
            continue
        history["test_loss"].append(model.binary_cross_entropy(model.forward(X_val), y_val))
        history["test_acc"].append(model.accuracy(X_val, y_val))
        if track_train:
            history["train_loss"].append(model.binary_cross_entropy(model.forward(X), y))
            history["train_acc"].append(model.accuracy(X, y))
    return history


def make_folds(n, k):
    order = np.random.default_rng(CV_SEED).permutation(n)
    return np.array_split(order, k)


def cross_validate(X, y, folds, learning_rate, batch_size, l2, epochs, select_epoch=True):
    """Train on k-1 folds and record the validation curve on the remaining fold, for each fold.
    The validation curves are averaged over the folds. With select_epoch set, the epoch count
    is the minimum of the averaged loss curve (one choice for all folds, so the score is not
    biased towards noisy runs); otherwise the score is taken after the last epoch."""
    loss_curves, acc_curves = [], []
    for i, val_idx in enumerate(folds):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        scaler = StandardScaler().fit(X[train_idx])
        X_tr, X_val = scaler.transform(X[train_idx]), scaler.transform(X[val_idx])
        y_tr, y_val = y[train_idx], y[val_idx]

        model = RegularizedNetwork(X.shape[1], l2=l2, seed=MODEL_SEED)
        history = train(model, X_tr, y_tr, learning_rate, batch_size, epochs, X_val, y_val,
                        track_train=False)
        loss_curves.append(history["test_loss"])
        acc_curves.append(history["test_acc"])

    loss_curves, acc_curves = np.array(loss_curves), np.array(acc_curves)
    mean_loss = loss_curves.mean(axis=0)
    best = int(np.argmin(mean_loss)) if select_epoch else epochs - 1
    return {"val_loss": float(mean_loss[best]), "val_loss_std": float(loss_curves[:, best].std()),
            "val_acc": float(acc_curves[:, best].mean()), "val_acc_std": float(acc_curves[:, best].std()),
            "best_epoch": best + 1}


def fit_and_evaluate(X_train, y_train, X_test, y_test, hp, seed, record_history=False):
    """Train on the full training set with fixed epochs and evaluate on the test set."""
    scaler = StandardScaler().fit(X_train)
    X_tr, X_te = scaler.transform(X_train), scaler.transform(X_test)
    model = RegularizedNetwork(X_train.shape[1], l2=hp["l2"], seed=seed)
    history = train(model, X_tr, y_train, hp["learning_rate"], hp["batch_size"], hp["epochs"],
                       *((X_te, y_test) if record_history else (None, None)))
    return model, scaler, history


def evaluate(model, scaler, X, y):
    X_s = scaler.transform(X)
    tn, fp, fn, tp = confusion_matrix(y, model.predict(X_s))
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return {"loss": float(model.binary_cross_entropy(model.forward(X_s), y)),
            "accuracy": model.accuracy(X_s, y),
            "precision": float(precision), "recall": float(recall),
            "f1": float(2 * precision * recall / (precision + recall)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def plot_heatmap(results, batch_size, path):
    grid = np.array([[results[(lr, batch_size, l2)]["val_acc"] for l2 in L2_STRENGTHS]
                     for lr in LEARNING_RATES])
    fig, ax = plt.subplots(figsize=(7, 4.8), facecolor=SURFACE)
    image = ax.imshow(grid, cmap="Blues", vmin=grid.min(), vmax=grid.max(), aspect="auto")
    best = np.unravel_index(np.argmax(grid), grid.shape)

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            dark_cell = grid[i, j] > (grid.min() + grid.max()) / 2
            ax.text(j, i, f"{grid[i, j]:.1%}", ha="center", va="center", fontsize=10,
                    fontweight="bold" if (i, j) == best else "normal",
                    color="white" if dark_cell else TEXT_PRIMARY)

    ax.set_xticks(range(len(L2_STRENGTHS)), labels=[f"{v:g}" for v in L2_STRENGTHS])
    ax.set_yticks(range(len(LEARNING_RATES)), labels=[f"{v:g}" for v in LEARNING_RATES])
    ax.set_xlabel("L2 regularization strength", color=TEXT_SECONDARY)
    ax.set_ylabel("Learning rate", color=TEXT_SECONDARY)
    ax.set_title(f"5-fold CV accuracy (batch size {batch_size})",
                 loc="left", color=TEXT_PRIMARY, fontsize=12, pad=12)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, format=lambda v, _: f"{v:.1%}")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_sensitivity(results, best, path):
    """CV loss when one hyperparameter is varied and the other two stay at their best values."""
    panels = [("Learning rate", LEARNING_RATES, 0), ("Batch size", BATCH_SIZES, 1),
              ("L2 strength", L2_STRENGTHS, 2)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), facecolor=SURFACE, sharey=True)

    for ax, (name, values, slot) in zip(axes, panels):
        keys = []
        for v in values:
            key = list(best)
            key[slot] = v
            keys.append(tuple(key))
        losses = [results[k]["val_loss"] for k in keys]
        x = np.arange(len(values))
        style_axes(ax, name, "Mean CV validation loss" if slot == 0 else "")
        ax.set_xlabel(name, color=TEXT_SECONDARY)
        ax.plot(x, losses, color=TRAIN_COLOR, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2)
        chosen = values.index(best[slot])
        ax.plot(x[chosen], losses[chosen], marker="o", markersize=11, color=TEST_COLOR,
                markeredgecolor=SURFACE, markeredgewidth=2, linestyle="none")
        ax.annotate(f"chosen {values[chosen]:g}\nloss {losses[chosen]:.3f}",
                    xy=(x[chosen], losses[chosen]), xytext=(0, 14), textcoords="offset points",
                    ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=9)
        ax.set_xticks(x, labels=[f"{v:g}" for v in values])
        ax.set_xlim(-0.5, len(values) - 0.5)

    axes[0].set_ylim(bottom=0)
    fig.suptitle("Sensitivity: one hyperparameter varied, the others at their chosen values",
                 x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    log = Logger()

    X_train, y_train = load_csv(LAB1_DIR / "fruit_train.csv")
    X_test, y_test = load_csv(LAB1_DIR / "fruit_test.csv")
    folds = make_folds(len(X_train), N_FOLDS)
    configs = list(itertools.product(LEARNING_RATES, BATCH_SIZES, L2_STRENGTHS))

    log("Lab 3 - Tuning the multilayer neural network from Lab 2")
    log("Model: (10/ReLU) - (8/ReLU)^2 - (4/ReLU) - (1/Sigmoid), 261 parameters")
    log(f"Training set: {len(X_train)} fruits, test set: {len(X_test)} fruits (test set not used for tuning)")
    log(f"Search space: learning rate {LEARNING_RATES}")
    log(f"              batch size    {BATCH_SIZES}")
    log(f"              L2 strength   {L2_STRENGTHS}")
    log(f"              epochs        1-{MAX_EPOCHS}, minimum of the fold-averaged validation loss curve")
    log(f"{len(configs)} configurations x {N_FOLDS}-fold cross-validation\n")

    # Baseline: Lab 2 hyperparameters, fixed 300 epochs, scored after the last epoch with the same folds
    baseline_cv = cross_validate(X_train, y_train, folds, BASELINE["learning_rate"],
                                 BASELINE["batch_size"], BASELINE["l2"], BASELINE["epochs"],
                                 select_epoch=False)
    log(f"Baseline (Lab 2: lr=0.05, batch=32, L2=0, 300 epochs): "
        f"CV loss {baseline_cv['val_loss']:.4f}, CV accuracy {baseline_cv['val_acc']:.4f}\n")

    # Grid search
    start_time = time.time()
    results = {}
    for n, (lr, bs, l2) in enumerate(configs, start=1):
        results[(lr, bs, l2)] = cross_validate(X_train, y_train, folds, lr, bs, l2, MAX_EPOCHS)
        r = results[(lr, bs, l2)]
        log(f"[{n:3d}/{len(configs)}] lr={lr:<6g} batch={bs:<4d} L2={l2:<7g}"
            f"-> CV loss {r['val_loss']:.4f}  acc {r['val_acc']:.4f}  epochs {r['best_epoch']:>3d}"
            f"  ({time.time() - start_time:.0f}s)")

    ranking = sorted(results, key=lambda k: results[k]["val_loss"])
    log("\nTop 10 configurations by mean CV validation loss")
    log(f"  {'rank':<6}{'lr':>8}{'batch':>7}{'L2':>9}{'CV loss':>10}{'CV acc':>9}{'epochs':>8}")
    for rank, key in enumerate(ranking[:10], start=1):
        r = results[key]
        log(f"  {rank:<6}{key[0]:>8g}{key[1]:>7d}{key[2]:>9g}{r['val_loss']:>10.4f}"
            f"{r['val_acc']:>9.4f}{r['best_epoch']:>8d}")

    best = ranking[0]
    best_cv = results[best]
    tuned = {"learning_rate": best[0], "batch_size": best[1], "l2": best[2],
             "epochs": best_cv["best_epoch"]}
    log(f"\nChosen hyperparameters: learning_rate={tuned['learning_rate']}, "
        f"batch_size={tuned['batch_size']}, l2={tuned['l2']}, epochs={tuned['epochs']}")

    # Retrain on the full training set and evaluate once on the test set
    results_by_model = {}
    for name, hp in (("baseline", BASELINE), ("tuned", tuned)):
        model, scaler, history = fit_and_evaluate(X_train, y_train, X_test, y_test, hp,
                                                  MODEL_SEED, record_history=True)
        results_by_model[name] = {"model": model, "scaler": scaler, "history": history,
                                  "train": evaluate(model, scaler, X_train, y_train),
                                  "test": evaluate(model, scaler, X_test, y_test)}

    # Robustness: repeat with several initialization seeds
    seed_accs = {}
    for name, hp in (("baseline", BASELINE), ("tuned", tuned)):
        accs = []
        for seed in ROBUSTNESS_SEEDS:
            model, scaler, _ = fit_and_evaluate(X_train, y_train, X_test, y_test, hp, seed)
            accs.append(evaluate(model, scaler, X_test, y_test)["accuracy"])
        seed_accs[name] = accs

    log("\nBaseline (Lab 2) vs tuned (Lab 3)")
    log(f"  {'':<34}{'baseline':>10}{'tuned':>10}")
    rows = [("5-fold CV validation loss", baseline_cv["val_loss"], best_cv["val_loss"], ".4f"),
            ("5-fold CV validation accuracy", baseline_cv["val_acc"], best_cv["val_acc"], ".4f")]
    for split in ("train", "test"):
        for metric in ("loss", "accuracy"):
            rows.append((f"{split} {metric}", results_by_model["baseline"][split][metric],
                         results_by_model["tuned"][split][metric], ".4f"))
    for metric in ("precision", "recall", "f1"):
        rows.append((f"test {metric}", results_by_model["baseline"]["test"][metric],
                     results_by_model["tuned"]["test"][metric], ".4f"))
    rows.append((f"test accuracy, mean of {len(ROBUSTNESS_SEEDS)} seeds", np.mean(seed_accs["baseline"]),
                 np.mean(seed_accs["tuned"]), ".4f"))
    rows.append(("  standard deviation", np.std(seed_accs["baseline"]), np.std(seed_accs["tuned"]), ".4f"))
    for label, b, t, fmt in rows:
        log(f"  {label:<34}{b:>10{fmt}}{t:>10{fmt}}")

    cm = results_by_model["tuned"]["test"]["confusion_matrix"]
    log("\nTuned model, test confusion matrix (rows = actual, columns = predicted)")
    log(f"  {'':<8}{'apple':>8}{'orange':>8}")
    log(f"  {'apple':<8}{cm['tn']:>8}{cm['fp']:>8}")
    log(f"  {'orange':<8}{cm['fn']:>8}{cm['tp']:>8}")

    # Save result snapshots
    with open(RESULTS_DIR / "grid_search.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "learning_rate", "batch_size", "l2", "cv_val_loss", "cv_val_loss_std",
                         "cv_val_accuracy", "cv_val_accuracy_std", "best_epoch"])
        for rank, key in enumerate(ranking, start=1):
            r = results[key]
            writer.writerow([rank, key[0], key[1], key[2], f"{r['val_loss']:.4f}", f"{r['val_loss_std']:.4f}",
                             f"{r['val_acc']:.4f}", f"{r['val_acc_std']:.4f}", r["best_epoch"]])

    plot_heatmap(results, tuned["batch_size"], RESULTS_DIR / "cv_heatmap.png")
    plot_sensitivity(results, best, RESULTS_DIR / "sensitivity.png")
    tuned_run = results_by_model["tuned"]
    plot_curves(tuned_run["history"], "train_loss", "test_loss", "Tuned model: binary cross-entropy loss",
                "Loss", RESULTS_DIR / "loss_curve.png", "{:.3f}")
    plot_curves(tuned_run["history"], "train_acc", "test_acc", "Tuned model: classification accuracy",
                "Accuracy", RESULTS_DIR / "accuracy_curve.png", "{:.1%}")
    plot_confusion_matrix(np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]),
                          tuned_run["test"]["accuracy"], RESULTS_DIR / "confusion_matrix.png")

    weights = {}
    for i, layer in enumerate(tuned_run["model"].layers, start=1):
        weights[f"W{i}"], weights[f"b{i}"] = layer.W, layer.b
    np.savez(RESULTS_DIR / "model_weights.npz", **weights,
             scaler_mean=tuned_run["scaler"].mean, scaler_std=tuned_run["scaler"].std)

    def rounded(d):
        return {k: (rounded(v) if isinstance(v, dict) else round(v, 4) if isinstance(v, float) else v)
                for k, v in d.items()}

    metrics = {
        "architecture": "(10/ReLU)-(8/ReLU)^2-(4/ReLU)-(1/Sigmoid)",
        "search_space": {"learning_rate": LEARNING_RATES, "batch_size": BATCH_SIZES,
                         "l2": L2_STRENGTHS,
                         "epochs": f"1-{MAX_EPOCHS}, minimum of the fold-averaged validation loss curve"},
        "selection": f"lowest mean {N_FOLDS}-fold CV validation loss on the training set",
        "baseline_hyperparameters": BASELINE,
        "tuned_hyperparameters": tuned,
        "baseline": rounded({"cv": baseline_cv, "train": results_by_model["baseline"]["train"],
                             "test": results_by_model["baseline"]["test"],
                             "test_accuracy_seeds": seed_accs["baseline"]}),
        "tuned": rounded({"cv": best_cv, "train": tuned_run["train"], "test": tuned_run["test"],
                          "test_accuracy_seeds": seed_accs["tuned"]}),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    log(f"\nResult snapshots saved to {RESULTS_DIR.relative_to(LAB3_DIR.parent)}/")
    log.save(RESULTS_DIR / "tuning_log.txt")


if __name__ == "__main__":
    main()
