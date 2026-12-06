# Lab Program 1 — Gradient Descent and MLP

**Aim:** Compare batch, stochastic and mini-batch GD on linear regression, and evaluate optimizer/LR and regularization choices using Fashion-MNIST MLPs.

**Method:** Eight optimizers/LR combinations use the same 1,600/400/500 train/validation/test split and six epochs. Four optimizer types: momentum SGD, Nesterov SGD, Adam and RMSprop. Scheduled LR uses exponential decay. A second experiment uses only 400 training examples with the same held-out sets and 18-epoch budget. Plain and residual networks have identical dense layer dimensions, with the skip connection as the main difference. Early stopping monitors validation loss and restores the best weights.

**Observation:** Inspect the train–validation gap and compare held-out accuracy rather than assuming every regularizer improves it. The number of updates differs among GD variants at the same number of epochs.

**Recorded result:** Constant-rate Adam reached 82.4% test accuracy. On the small training split the plain MLP reached 90.5% training versus 78.25% validation accuracy, indicating a generalization gap. Residual MLP achieved 76.2% test accuracy versus 74.4% for plain. Early stopping ended after 11 epochs. Dropout and augmentation did not improve test accuracy in this run.

## Output

[Recorded text output](output.txt)

![Recorded program output](images/output.png)

### Visualizations

![Gradient Descent](images/gradient_descent.png)

![Optimizers](images/optimizers.png)

![Overfitting](images/overfitting.png)

![Regularization](images/regularization.png)
