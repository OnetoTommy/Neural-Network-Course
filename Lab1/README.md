# Lab 1 – Develop a Multilayer (Deep) Neural Network

## Task 1: Deep neural network – [lab1_deep_nn.py](lab1_deep_nn.py)

Binary classifier, written from scratch in NumPy (forward pass, backpropagation, mini-batch gradient descent):

| Layer | Neurons | Activation |
|---|---|---|
| 1 | 10 | ReLU |
| 2 | 8 | ReLU |
| 3 | 8 | ReLU |
| 4 | 4 | ReLU |
| 5 | 1 | Sigmoid |

Weights use He initialization (ReLU layers) and Xavier initialization (sigmoid layer). The loss is binary cross-entropy.

## Task 2: Training set – [lab1_dataset.py](lab1_dataset.py)

**Objects:** apples (label 0) vs. oranges (label 1). Each fruit is described by 5 features:

| Feature | Meaning |
|---|---|
| `weight_g` | mass in grams |
| `diameter_cm` | widest diameter in cm |
| `hue_deg` | skin color hue (0 = red, 30 = orange, 60 = yellow, 90+ = green) |
| `roughness` | skin texture, 0 = smooth/waxy to 1 = dimpled |
| `sugar_brix` | sugar content in degrees Brix |

The 1,000 samples are synthetic, generated from per-class distributions that resemble real fruit. Red, yellow and green apple varieties are included, and weight, size and sugar overlap between the classes, so no single feature separates them. The data is split 80/20 into [fruit_train.csv](fruit_train.csv) (800) and [fruit_test.csv](fruit_test.csv) (200).

## How to run

```bash
cd Lab1
python3 lab1_dataset.py    # build and save the training / test CSVs
python3 lab1_deep_nn.py    # build, train and evaluate the network
```

## Results – [results/lab1_output.txt](results/lab1_output.txt)

Test accuracy is 95.0% (99.4% on the training set). The full training curves and the confusion matrix are in [Lab 2](../Lab2/README.md).
