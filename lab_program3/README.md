# Lab Program 3 — Residual CNN and Transfer Learning

**Aim:** Evaluate skip connections, batch normalization, augmentation, pretrained feature extraction, fine-tuning and visual explanations.

**Method:** Four CNN variants use the same 2,400/400/500 CIFAR-10 split and six-epoch budget. The transfer experiment uses ImageNet-pretrained MobileNetV2 at 96×96 resolution. Following a common three-epoch frozen warmup, both branches begin from the same checkpoint and train for three more epochs with the same learning rate. The fine-tuning branch enables the last 20 layers except batch normalization layers. Grad-CAM uses gradients of the predicted class score with respect to the custom CNN's final convolution feature maps; it is a qualitative explanation, not proof of causality.

**Recorded result:** Plain CNN 33.4%, residual CNN 30.4%, residual+BN 8.2%, and residual+BN+augmentation 13.8%. The small custom models underperformed, and the BN variants were near chance, so the results do not support an accuracy-improvement claim. The Grad-CAM example is an incorrect prediction (bird classified as airplane), illustrating why explanations need to be inspected along with predictions. Frozen MobileNetV2 features achieved 80.2%; partial fine-tuning achieved 81.0% with more trainable parameters.

## Output

[Recorded text output](output.txt)

![Recorded program output](images/output.png)

### Visualizations

![Residual comparison](images/residual_comparison.png)

![Feature maps](images/feature_maps.png)

![Grad-CAM](images/grad_cam.png)

![Transfer learning](images/transfer_learning.png)
