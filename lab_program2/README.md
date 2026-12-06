# Lab Program 2 — Hugging Face and CNN

**Aim:** Load a public Hub dataset and model card, implement 2-D convolution (the cross-correlation convention used in CNNs) and max-pooling in NumPy, then train a basic CIFAR-10 CNN.

**Method:** Display numeric arrays for a 5×5 input, vary kernel size, stride and zero-padding, and report shapes. Fetch a DistilBERT model card and AG News example. Train a two-convolution CNN on 3,000 training images, with 500 validation and 500 test images for eight epochs.

**Recorded result:** NumPy output shapes changed as expected with size, stride and padding. The Hub returned the model card and text/label dataset fields. The small CNN scored 51.8% on 500 held-out images.

## Output

[Recorded text output](output.txt)

![Recorded program output](images/output.png)

### Visualizations

![Cnn Learning](images/cnn_learning.png)

![Numpy Operations](images/numpy_operations.png)
