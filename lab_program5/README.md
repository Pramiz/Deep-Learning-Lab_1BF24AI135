# Lab Program 5 — RNN, BPTT and Spoken Digits

**Aim:** Implement a tanh RNN with NumPy, derive BPTT and check gradients numerically, then classify spoken digits from MFCC sequences.

**Method:** The output softmax uses the final hidden state. Backpropagate gradients across every time step; use central finite differences for every parameter element with epsilon 10^-5. Download FSDD, prepare 13 MFCC coefficients per frame, pad/truncate to 80 frames and normalize real frames using training-set statistics. Use disjoint speakers for train, validation and testing. Train a masked SimpleRNN classifier for 15 epochs.

**Recorded result:** Maximum finite-difference error across all five parameter arrays was approximately 1.052 × 10^-11, confirming this implementation's gradient calculation for the checked example. The RNN achieved 48.5% on the unseen test speaker, above ten-class chance but with substantial room for improvement.

## Output

[Recorded text output](output.txt)

![Recorded program output](images/output.png)

### Visualizations

![Hidden States](images/hidden_states.png)

![Mfcc](images/mfcc.png)

![Spoken Digit Accuracy](images/spoken_digit_accuracy.png)
