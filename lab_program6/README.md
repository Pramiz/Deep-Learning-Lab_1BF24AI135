# Lab Program 6 — Recurrent Models and Gradient Clipping

**Aim:** Compare SimpleRNN, LSTM and GRU on delayed-bit memory; demonstrate vanishing/exploding gradients and clipping; compare masked sentiment RNN architectures.

**Method:** Given 40 time steps, predict the first bit after 39 random distractor values. All recurrent architectures use 32 units and the same sample split and epoch budget. The gradient demonstration uses repeated scalar multiplication, then compares unstable recurrence optimization with and without global gradient clipping. For IMDB, compare single, stacked and bidirectional GRU models with a shared embedding size, padded 100-token sequences, masking, and five epochs. Report held-out accuracy, parameter count and training wall time (fit only). Timing depends on the machine and concurrent load.

**Recorded result:** SimpleRNN and LSTM achieved 100% on this particular synthetic split; GRU achieved 52.75%. This is not a general ranking of architectures. The 40-step gradient vanished for multiplier 0.5 and exploded for multiplier 1.5. Norm clipping reduced the example norm from 150 to 5; the unclipped optimization diverged. On IMDB the single GRU achieved 72.83%, stacked GRU 64.67%, and bidirectional GRU 72.50%; the deeper models used more parameters.

## Output

[Recorded text output](output.txt)

![Recorded program output](images/output.png)

### Visualizations

![Gradient Behavior](images/gradient_behavior.png)

![Memory Comparison](images/memory_comparison.png)

![Sentiment Comparison](images/sentiment_comparison.png)
