# Lab 2 – Training of a Multilayer Neural Network

**Task 1:** Train the multilayer neural network from Lab 1 on the training set developed in Lab 1.

- **Network** ([Lab1/lab1_deep_nn.py](../Lab1/lab1_deep_nn.py)): (10/ReLU) – (8/ReLU)² – (4/ReLU) – (1/Sigmoid), 261 trainable parameters, written from scratch in NumPy
- **Training set** ([Lab1/fruit_train.csv](../Lab1/fruit_train.csv)): 800 fruits, apples (0) vs. oranges (1), described by 5 features: weight, diameter, skin hue, skin roughness and sugar content. Evaluated on 200 held-out fruits ([Lab1/fruit_test.csv](../Lab1/fruit_test.csv))
- **Training:** mini-batch gradient descent, binary cross-entropy loss, learning rate 0.05, batch size 32, 300 epochs, features standardized with training-set statistics

## How to run

```bash
python3 Lab2/lab2_train.py
```

Requires `numpy` and `matplotlib`. All outputs are written to [results/](results/).

## Results

| | Loss | Accuracy |
|---|---|---|
| Before training (test set) | – | 37.5% |
| Training set | 0.014 | 99.5% |
| Test set | 0.277 | **95.0%** |

On the test set, with orange as the positive class: precision 0.925, recall 0.980, F1 0.952.

### Loss
![Training and test loss per epoch](results/loss_curve.png)

### Accuracy
![Training and test accuracy per epoch](results/accuracy_curve.png)

### Confusion matrix (test set)
![Test-set confusion matrix](results/confusion_matrix.png)

8 of 99 apples were classified as oranges, and 2 of 101 oranges as apples. The errors are fruits whose features fall in the region where the two classes overlap, such as yellow-orange skin with medium texture.

### Observation: overfitting after about 40 epochs

Training loss keeps falling for all 300 epochs. Test loss reaches its minimum (0.117) at epoch 38 and then rises again. Test accuracy peaks at 97.5% at epoch 34 and settles at 95%. From that point the network is memorizing the training samples rather than learning patterns that generalize. Early stopping around epoch 40, or L2 regularization, would likely keep test accuracy near its peak.

## Result files

| File | Content |
|---|---|
| [training_log.txt](results/training_log.txt) | Full console output of the training run |
| [loss_curve.png](results/loss_curve.png) | Training / test loss per epoch |
| [accuracy_curve.png](results/accuracy_curve.png) | Training / test accuracy per epoch |
| [confusion_matrix.png](results/confusion_matrix.png) | Test-set confusion matrix |
| [metrics.json](results/metrics.json) | Final metrics and hyperparameters |
| [model_weights.npz](results/model_weights.npz) | Trained weights and biases of all 5 layers, plus the feature scaler |
