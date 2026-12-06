# Deep Learning — Self-Learning Laboratory

**USN:** 1BF24AI135  
**Component:** Continuous evaluation (six lab programs)

Each folder contains its Python program, a recorded execution output, and output images. The experiments use intentionally small subsets for practical CPU execution. Seed: 42. Test examples are separate from training and validation examples. Accuracy values are from one run, not claims about the full benchmark.

| Program | Topic | Files |
|---|---|---|
| 1 | Gradient descent, optimizers, learning rates, regularization and residual MLP | [Lab 1](lab_program1/) |
| 2 | Hugging Face Hub, NumPy convolution/pooling, CIFAR-10 CNN | [Lab 2](lab_program2/) |
| 3 | Residual CNN, augmentation, batch normalization, MobileNetV2 and Grad-CAM | [Lab 3](lab_program3/) |
| 4 | AG News multi-kernel text CNN, mean embedding baseline, gated-convolution ablation | [Lab 4](lab_program4/) |
| 5 | NumPy RNN, BPTT, finite-difference gradient verification, spoken digits with MFCC | [Lab 5](lab_program5/) |
| 6 | RNN/LSTM/GRU memory task, gradients, clipping and masked sentiment classification | [Lab 6](lab_program6/) |

## Run locally

Use Python 3.11 or 3.12, and run from the repository root:

```bash
python -m pip install -r requirements.txt
python lab_program1/lab_program1.py
python lab_program2/lab_program2.py
python lab_program3/lab_program3.py
python lab_program4/lab_program4.py
python lab_program5/lab_program5.py
python lab_program6/lab_program6.py
```

A network connection is required for the initial dataset downloads and MobileNetV2 pretrained weights. No API key is required for the public datasets. Each program saves its figures into its own `images/` folder. The captured-output PNGs are rendered from the actual recorded stdout, not fabricated screenshots. Run times vary by hardware; random initialization and numerical platform differences can affect scores.

## Data sources

- Fashion-MNIST and CIFAR-10 via Keras datasets.
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) and [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased) via Hugging Face Hub.
- [MobileNetV2](https://keras.io/api/applications/mobilenet/) with ImageNet weights via Keras Applications.
- [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), converted to MFCC sequences with librosa; speaker-disjoint train/validation/test sets.
- IMDB sentiment dataset via Keras and a synthetic delayed-bit memory task.

Datasets and downloaded weights are not checked into this repository.

To regenerate an individual recorded output image after running a program (example for Lab 1):

```bash
python -u lab_program1/lab_program1.py > lab_program1/output.txt 2>&1
python capture_outputs.py 1
```

`capture_outputs.py` retains the program's result lines and omits download progress and library warnings. It uses DejaVu Sans Mono when available, otherwise the Pillow default font. Each `README.md` inside a lab folder also describes the experiment and links its output images.
