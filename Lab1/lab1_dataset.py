"""
Lab 1 - Task 2: Develop a training set

Objects chosen: fruits - APPLES vs. ORANGES (binary classification).

Each fruit is described by 5 measurable features:
    1. weight_g       - mass in grams
    2. diameter_cm    - widest diameter in centimeters
    3. hue_deg        - dominant skin color hue in degrees (0 = red, 30 = orange, 60 = yellow, 90+ = green)
    4. roughness      - skin texture on a 0..1 scale (0 = smooth/waxy, 1 = dimpled/pitted)
    5. sugar_brix     - sugar content in degrees Brix

Label:
    0 = apple
    1 = orange

The samples are generated from per-class distributions chosen to resemble
real produce. The classes overlap on single features (e.g. weight, diameter,
sugar), so the network has to combine several features to classify well.
Red, yellow and green apple varieties are included so that hue alone is not enough.
"""

import csv

import numpy as np

FEATURE_NAMES = ["weight_g", "diameter_cm", "hue_deg", "roughness", "sugar_brix"]
CLASS_NAMES = {0: "apple", 1: "orange"}


def _make_apples(n, rng):
    # Mix of apple varieties: red (e.g. Gala), yellow (Golden Delicious), green (Granny Smith).
    variety = rng.choice([0, 1, 2], size=n, p=[0.5, 0.25, 0.25])
    hue_mean = np.array([10.0, 50.0, 95.0])[variety]

    weight = rng.normal(170.0, 30.0, n)
    diameter = rng.normal(7.3, 0.6, n)
    hue = rng.normal(hue_mean, 8.0)
    roughness = rng.normal(0.20, 0.10, n)
    sugar = rng.normal(12.5, 1.8, n)
    return np.column_stack([weight, diameter, hue, roughness, sugar])


def _make_oranges(n, rng):
    weight = rng.normal(190.0, 35.0, n)
    diameter = rng.normal(7.8, 0.7, n)
    hue = rng.normal(30.0, 7.0, n)
    roughness = rng.normal(0.55, 0.15, n)
    sugar = rng.normal(11.0, 1.5, n)
    return np.column_stack([weight, diameter, hue, roughness, sugar])


def make_fruit_dataset(n_samples=1000, seed=42):
    """Return features X with shape (n_samples, 5) and labels y with shape (n_samples, 1)."""
    rng = np.random.default_rng(seed)
    n_apples = n_samples // 2
    n_oranges = n_samples - n_apples

    X = np.vstack([_make_apples(n_apples, rng), _make_oranges(n_oranges, rng)])
    y = np.concatenate([np.zeros(n_apples), np.ones(n_oranges)]).reshape(-1, 1)

    # Keep values physically meaningful.
    X[:, 0] = np.clip(X[:, 0], 60.0, None)       # weight
    X[:, 1] = np.clip(X[:, 1], 4.0, None)        # diameter
    X[:, 2] = np.clip(X[:, 2], 0.0, 130.0)       # hue
    X[:, 3] = np.clip(X[:, 3], 0.0, 1.0)         # roughness
    X[:, 4] = np.clip(X[:, 4], 5.0, None)        # sugar

    order = rng.permutation(n_samples)
    return X[order], y[order]


def train_test_split(X, y, test_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_test = int(len(X) * test_ratio)
    test_idx, train_idx = order[:n_test], order[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class StandardScaler:
    """Scale each feature to zero mean and unit variance (fit on the training set only)."""

    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


def save_csv(path, X, y):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURE_NAMES + ["label", "fruit"])
        for features, label in zip(X, y.ravel()):
            writer.writerow([f"{v:.3f}" for v in features] + [int(label), CLASS_NAMES[int(label)]])


if __name__ == "__main__":
    X, y = make_fruit_dataset(n_samples=1000)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    save_csv("fruit_train.csv", X_train, y_train)
    save_csv("fruit_test.csv", X_test, y_test)

    print(f"Training set: {len(X_train)} samples -> fruit_train.csv")
    print(f"Test set:     {len(X_test)} samples -> fruit_test.csv")
    print("\nPer-class feature means (training set):")
    print(f"{'class':<8}" + "".join(f"{name:>13}" for name in FEATURE_NAMES))
    for label, name in CLASS_NAMES.items():
        means = X_train[y_train.ravel() == label].mean(axis=0)
        print(f"{name:<8}" + "".join(f"{m:>13.2f}" for m in means))
