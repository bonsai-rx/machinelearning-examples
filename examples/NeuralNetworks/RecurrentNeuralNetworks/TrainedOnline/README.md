# Training an RNN online to predict a sine wave

The following example shows how to use Bonsai.ML.Torch to build custom models and training procedures directly in Bonsai. The model is a recurrent neural network (RNN), which is trained online to predict the next sample of a sine wave from the samples that came before it.

## Model Specification

The workflow simulates one sample of a sine wave on each tick $t$ of a timer:

$$
x_t = \frac{t}{10} \bmod 2\pi, \quad y_t = \sin(x_t)
$$

The samples are collected into a sliding window of the $N$ most recent samples, where $N$ is the `Steps` property of the workflow. Each window is paired with the same window shifted one sample ahead, so that the target of every sample in the input is the sample that follows it:

$$
\text{input} = (y_{t-N}, \dots, y_{t-1}), \quad \text{target} = (y_{t-N+1}, \dots, y_t)
$$

The RNN reads the input window one sample at a time. At each step it combines the current sample $y_t$ with its previous hidden state $h_{t-1}$ to compute the next hidden state $h_t$. The hidden state starts at zero at the beginning of every window.

$$
h_t=\tanh(y_t W_{ih}^T + b_{ih} + h_{t-1} W_{hh}^T + b_{hh})
$$

A fully connected layer reads the prediction of the next sample out of the hidden state at each step:

$$
\hat{y}_{t+1} = h_t W^T + b
$$

A single sample does not determine the one that follows it, since the sine wave passes through every value once while rising and once while falling. The hidden state carries the history the model needs to tell the two apart.

The loss is the mean squared error (MSE) between the predictions and the targets of a window:

$$
L = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|^2
$$

The Adam optimizer trains the weights of the model, $W_{ih}$, $W_{hh}$ and $W$, as well as the bias terms $b_{ih}$, $b_{hh}$ and $b$. The model takes one optimization step for each window, and a new window arrives with every sample.

### Workflow

Below is the example workflow.

:::workflow
![Train RNN](TrainRnn.bonsai)
:::

The workflow can be broken down into the following sections.

1. `Steps` - The number of samples in each window, which is 50 by default. It is exposed as the `Steps` property of the workflow.
2. `SimulatedData` - Converts each tick of a `Timer` with a period of 100 ms into a sample of the sine wave, and collects the samples into the input and target windows. Each window is a tensor with the shape (sequence length, batch size, input size), which is ($N$, 1, 1). The windows are shared through the `Input` and `Target` subjects.
3. `RecurrentNeuralNetwork` - Creates the model with `CreateModule`, which builds a single module out of the modules inside it. The input goes through a `RecurrentNeuralNetwork` module with one layer, and the output of that module goes through a `Linear` readout layer. The module returns the predictions together with the final hidden state. The `HiddenSize` property of the workflow, which is 32 by default, sets both the number of hidden units and the input size of the readout layer. The model is shared through the `Rnn` subject.
4. `Optimizer` and `Scheduler` - The Adam optimizer is created with the parameters of the model and a learning rate of 0.01. A linear learning rate scheduler lowers the learning rate to a tenth of that value over the first 1000 optimization steps.
5. `Criterion` - The loss function, which computes the mean squared error.
6. Training - Each `Input` window goes through the model with `Forward`, and the result is shared through the `RnnOutput` subject. The predictions are paired with the `Target` window and go through the criterion to compute the loss. `Backward` then computes the gradients of the loss, `OptimizationStep` updates the parameters of the model, `ZeroGradient` clears the gradients for the next window, and `SchedulerStep` advances the learning rate scheduler.
7. `Visualizer` - Displays the newest sample of the target alongside the prediction of the model for that sample, and the loss of each window.
