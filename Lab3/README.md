# Lab 3 – Tuning of a Multilayer Neural Network

**Task 1:** Tune the neural network trained in Labs 1 and 2 by optimizing its hyperparameters.

- **Network** ([Lab1/lab1_deep_nn.py](../Lab1/lab1_deep_nn.py)): (10/ReLU) – (8/ReLU)² – (4/ReLU) – (1/Sigmoid), 261 trainable parameters. The architecture is unchanged; only the training hyperparameters are tuned. L2 weight decay is added to the gradient-descent update.
- **Data:** the Lab 1 apples-vs-oranges set, with 800 training fruits ([fruit_train.csv](../Lab1/fruit_train.csv)) and 200 test fruits ([fruit_test.csv](../Lab1/fruit_test.csv))
- **Baseline:** the Lab 2 settings, which were learning rate 0.05, batch size 32, no regularization and 300 epochs

## Method

| Hyperparameter | Values searched |
|---|---|
| Learning rate | 0.01, 0.03, 0.1, 0.3, 0.6 |
| Batch size | 16, 32, 64, 128 |
| L2 strength λ | 0, 0.0001, 0.001, 0.01, 0.03 |
| Epochs | 1–200 |

1. **Grid search:** all 5 × 4 × 5 = 100 combinations of learning rate, batch size and L2 strength.
2. **5-fold cross-validation on the training set only:** each combination is trained 5 times, each time on 4/5 of the training set, and validated on the remaining 1/5. The 5 validation-loss curves are averaged, and the epoch count is the minimum of that averaged curve. The combination with the lowest mean validation loss wins.
3. **Final model:** retrained on all 800 training fruits with the chosen settings, then evaluated **once** on the test set. The test set is never used to choose a hyperparameter.
4. **Robustness check:** baseline and tuned models are each retrained with 5 different weight-initialization seeds.

Picking a single epoch count from the *averaged* curve matters. An earlier version let each fold early-stop on its own validation fold and then scored that same fold. That favored noisy high-learning-rate runs that happened to dip low, so its "best" settings did worse on the test set.

## How to run

```bash
python3 Lab3/lab3_tune.py
```

Requires `numpy` and `matplotlib`, and takes about 5 minutes. All outputs are written to [results/](results/).

## Results

**Chosen hyperparameters:** learning rate **0.3**, batch size **64**, L2 λ **0.01**, **192** epochs

| | Baseline (Lab 2) | Tuned (Lab 3) |
|---|---|---|
| 5-fold CV validation loss | 0.141 | **0.067** |
| 5-fold CV validation accuracy | 97.0% | **97.9%** |
| Training accuracy | 99.5% | 98.9% |
| Test loss | 0.277 | **0.100** |
| Test accuracy | 95.0% | **96.5%** |
| Test precision / recall / F1 | 0.925 / 0.980 / 0.952 | **0.943 / 0.990 / 0.966** |
| Test accuracy, 5 seeds (mean ± std) | 95.1% ± 0.6% | **96.5% ± 0.0%** |

Tuning cut the test loss by almost two-thirds, from 0.277 to 0.100, and test errors fell from 10 to 7. Training accuracy went *down* slightly while test accuracy went up, so the tuned network memorizes less and generalizes better. That fixes the overfitting seen in Lab 2. The improvement held for every seed, so it isn't luck of one initialization.

### Effect of each hyperparameter
![Sensitivity of CV loss to each hyperparameter](results/sensitivity.png)

- **Learning rate** matters most. At 0.01 the network learns too slowly to converge in 200 epochs (CV loss 0.16). From 0.1 up the loss levels off, with the minimum at 0.3. At 0.6 the loss starts rising again.
- **Batch size** barely matters in this range (16–128).
- **L2 regularization** is what fixes the overfitting. All 10 best combinations use λ = 0.01. At λ = 0.03 the penalty is too strong and the network underfits.

### Learning rate × L2 strength (batch size 64)
![CV accuracy heatmap](results/cv_heatmap.png)

### Tuned model training curves
![Training and test loss per epoch](results/loss_curve.png)
![Training and test accuracy per epoch](results/accuracy_curve.png)

In Lab 2 the test loss reached its minimum at epoch 38 and then rose steadily, to 0.277 by epoch 300. With L2 regularization the gap between training and test loss stays roughly constant, so there is no upward drift. The curve is jagged because a learning rate of 0.3 takes large steps.

The chosen 192 epochs is close to the 200-epoch limit, but that doesn't mean more epochs are needed. From about epoch 75 the averaged CV validation loss stays between 0.067 and 0.079 with no downward trend, and epoch 192 is simply the lowest point of that plateau.

### Confusion matrix (test set)
![Test-set confusion matrix](results/confusion_matrix.png)

6 of 99 apples were classified as oranges, down from 8 in Lab 2, and 1 of 101 oranges as an apple, down from 2.

## Result files

| File | Content |
|---|---|
| [tuning_log.txt](results/tuning_log.txt) | Full console output, including the CV score of every combination |
| [grid_search.csv](results/grid_search.csv) | All 100 combinations ranked by CV loss |
| [sensitivity.png](results/sensitivity.png) | CV loss when one hyperparameter changes at a time |
| [cv_heatmap.png](results/cv_heatmap.png) | CV accuracy over learning rate × L2 strength |
| [loss_curve.png](results/loss_curve.png) / [accuracy_curve.png](results/accuracy_curve.png) | Tuned model's training / test curves |
| [confusion_matrix.png](results/confusion_matrix.png) | Tuned model's test-set confusion matrix |
| [metrics.json](results/metrics.json) | Chosen hyperparameters, baseline vs tuned metrics |
| [model_weights.npz](results/model_weights.npz) | Tuned weights and biases of all 5 layers, plus the feature scaler |
