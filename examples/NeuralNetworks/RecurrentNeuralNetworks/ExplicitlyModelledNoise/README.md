# Training an RNN online with explicitly modelled noise

The following example shows how to use Bonsai.ML.Torch to train a model on noisy data with a loss function that models the noise. It builds on the [RNN trained online to predict a sine wave](../TrainedOnline/README.md), adding Gaussian noise to the sine wave and replacing the mean squared error with a Gaussian likelihood, so that the model estimates the level of the noise as well as the next sample. The example contains two workflows. The first learns a single noise variance as a parameter of the loss function, and the second has the network predict a variance for every sample.

## Model Specification

The workflows simulate one sample of a noisy sine wave on each tick $t$ of a timer:

$$
x_t = \frac{t}{10} \bmod 2\pi, \quad y_t = \sin(x_t) + \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, \sigma^2)
$$

The noise has a standard deviation of $\sigma = 0.5$. The samples are collected into a sliding window of the $N$ most recent samples, where $N$ is the `Steps` property of the workflow, and each window is paired with the same window shifted one sample ahead. Both the input and the target hold noisy samples:

$$
\text{input} = (y_{t-N}, \dots, y_{t-1}), \quad \text{target} = (y_{t-N+1}, \dots, y_t)
$$

The RNN reads the input window one sample at a time, combining the current sample $y_t$ with its previous hidden state $h_{t-1}$ to compute the next hidden state $h_t$. The hidden state starts at zero at the beginning of every window.

$$
h_t=\tanh(y_t W_{ih}^T + b_{ih} + h_{t-1} W_{hh}^T + b_{hh})
$$

The noise in the next sample is independent of everything the model has read, so no prediction can match the target exactly. Instead of a single value, the model describes the next sample with a Gaussian distribution, which has a mean $\hat{y}_{t+1}$ and a variance $\hat{\sigma}^2_{t+1}$. The negative log likelihood of the target under that distribution is:

$$
-\log p(y \mid \hat{y}, \hat{\sigma}^2) = \frac{1}{2}\log\hat{\sigma}^2 + \frac{(y - \hat{y})^2}{2\hat{\sigma}^2} + \frac{1}{2}\log 2\pi
$$

Both workflows represent the variance by its logarithm $s = \log\hat{\sigma}^2$, which keeps the variance positive for any value of $s$. The loss of a sample is twice the negative log likelihood without the constant term:

$$
\ell = (y - \hat{y})^2 e^{-s} + s
$$

The first term divides the squared error by the variance, and the second term penalizes a large variance. Unlike the mean squared error, this loss can be negative.

## Learning the noise variance as a parameter of the loss

In the first workflow the log variance $s$ is a single trainable parameter of the loss function, shared by every sample. A fully connected layer reads the mean out of the hidden state at each step:

$$
\hat{y}_{t+1} = h_t W^T + b
$$

The loss of a window is the mean squared error of the window scaled by the variance, plus the log variance:

$$
L = e^{-s}\,\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2 + s
$$

For a given set of predictions the loss is lowest when $e^s$ equals the mean squared error, so $e^s$ follows the mean squared error of the model during training. That error is the variance of the noise plus the error of the predictions with respect to the underlying sine wave, so $e^s$ approaches $\sigma^2$ as the predictions improve. Since $s$ is the same for every sample, it scales the gradients of the weights without changing their direction.

Below is the example workflow.

:::workflow
![Train RNN with noise aware loss](TrainRnnWithNoiseAwareLoss.bonsai)
:::

The workflow can be broken down into the following sections.

1. `Steps` - The number of samples in each window, which is 50 by default. It is exposed as the `Steps` property of the workflow.
2. `RNG` - A random number generator created by `CreateGenerator` with a seed of 0, which makes the noise the same in every run.
3. `SimulatedData` - Converts each tick of a `Timer` with a period of 100 ms into a sample of the sine wave, adds a noise sample that `Normal` draws from the generator, and collects the noisy samples into the input and target windows. Each window is a tensor with the shape (sequence length, batch size, input size), which is ($N$, 1, 1). The windows are shared through the `Input` and `Target` subjects.
4. `RecurrentNeuralNetwork` - Creates the model with `CreateModule`. The input goes through a `RecurrentNeuralNetwork` module with one layer, and the output of that module goes through a `Linear` readout layer with one output. The module returns the predictions together with the final hidden state. The `HiddenSize` property of the workflow, which is 32 by default, sets both the number of hidden units and the input size of the readout layer. The model is shared through the `Rnn` subject.
5. `NoiseAwareLoss` - Creates the loss function with `CreateModule`. The module takes the predictions and the targets, computes their mean squared error, and combines it with the log variance. `RegisterParameter` makes the log variance a trainable parameter of the module named `LogVariance`, which starts at zero. The loss function is shared through the `Criterion` subject.
6. `Optimizer` and `Scheduler` - `CollectParameters` gathers the parameters of both the model and the loss function, so that the optimizer trains the log variance together with the weights of the model. The Adam optimizer is created with those parameters and a learning rate of 0.01. A linear learning rate scheduler lowers the learning rate to a tenth of that value over the first 1000 optimization steps.
7. Training - Each `Input` window goes through the model with `Forward`, and the result is shared through the `RnnOutput` subject. The predictions are paired with the `Target` window and go through the criterion to compute the loss, which is shared through the `LossTensor` subject. `Backward` then computes the gradients of the loss, `OptimizationStep` updates the parameters of the model and of the loss function, `ZeroGradient` clears the gradients for the next window, and `SchedulerStep` advances the learning rate scheduler.
8. `LogVariance` - Emits the value of the `LogVariance` parameter of the loss function each time a loss is computed.
9. `Visualizer` - Displays the newest sample of the target alongside the prediction of the model for that sample, and the loss of each window.

## Predicting the noise variance with the network

In the second workflow the network predicts the log variance of every sample. The readout layer has two outputs for each step, the mean and the log variance:

$$
(\hat{y}_{t+1}, s_{t+1}) = h_t W^T + b
$$

The loss of a window is the mean of the loss of its samples, each with its own variance:

$$
L = \frac{1}{N}\sum_{i=1}^N \left[(y_i - \hat{y}_i)^2 e^{-s_i} + s_i\right]
$$

A sample with a large predicted variance contributes less to the gradient of the mean, and the model can represent noise whose level changes over time. The noise in this example has a constant level, so the predicted variance settles on a similar value at every step.

Below is the example workflow.

:::workflow
![RNN with explicit noise](RnnWithExplicitNoise.bonsai)
:::

The workflow has the same sections as the first one, with the following differences.

1. `Generator` - The random number generator, which is shared through the `Generator` subject.
2. `RecurrentNeuralNetwork` - The `Linear` readout layer has two outputs. `Index` separates them into the mean and the log variance, each with the shape ($N$, 1, 1). The module returns the mean, the log variance and the final hidden state.
3. `GaussianNegativeLogLikelihood` - Creates the loss function with `CreateModule`. The module takes the means, the log variances and the targets, and has no parameters of its own.
4. `Optimizer` - The Adam optimizer is created with the parameters of the model alone.
5. Training - The means and the log variances from `RnnOutput` are paired with the `Target` window and go through the criterion to compute the loss.
6. `Visualizer` - Displays the newest sample of the target alongside the predicted mean +/- one predicted standard deviation, and the loss of each window.
