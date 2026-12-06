# Lab Program 4 — AG News Text Classification

**Aim:** Compare mean-pooled embeddings, a multi-kernel 1D CNN, and a student-designed gated convolution extension.

**Method:** AG News has four categories. Use 5,000 training, 1,000 validation and 1,000 test examples. Adapt text vocabulary on training data alone. Three parallel Conv1D branches use kernel widths 3, 4 and 5. The gated extension multiplies each ReLU feature map by a learnable sigmoid gate with the same kernel width. Remove the gates for the ablation; all models use the same split, embedding dimension and six-epoch training budget. Report parameter count and accuracy difference in percentage points.

**Recorded result:** Mean pooling: 83.9%; multi-kernel CNN: 87.3%; gated CNN: 86.6%. The gates reduced test accuracy by 0.7 percentage points while increasing parameter count. The extension therefore did not provide a test-set improvement in this run.

## Output

[Recorded text output](output.txt)

![Recorded program output](images/output.png)

### Visualizations

![Ablation](images/ablation.png)
