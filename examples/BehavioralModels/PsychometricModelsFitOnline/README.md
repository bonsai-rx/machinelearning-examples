# Fitting psychometric models online to mouse decisions

The following example shows how to use Bonsai.ML.Torch to fit models of behavior one trial at a time. Two models of the choices of a mouse in a visual decision-making task are defined with `CreateModule` from tensor operations and trainable parameters, without any neural network layers. The workflow replays the trials of one mouse from its first training session onwards and fits both models side by side with one step of gradient descent per trial, so that the parameters of the models follow the behavior of the mouse as it learns the task.

## Dataset

The data comes from the behavioral dataset of the [International Brain Laboratory](https://www.internationalbrainlab.com/), which is described in [Standardized and reproducible measurement of decision-making in mice](https://doi.org/10.7554/eLife.63711) and available on [figshare](https://doi.org/10.6084/m9.figshare.11636748). In each trial of the task, a visual grating appears on the left or on the right of a screen, and the mouse reports the side of the grating by turning a wheel that moves it to the center of the screen. The contrast of the grating sets the difficulty of the trial.

The example uses the mouse `CSHL_003`, which has 79 sessions and 51,669 trials with a response. The first 13 sessions only show gratings with a contrast of 100% or 50%. Lower contrasts are introduced over the following sessions, and from the seventeenth session on the contrasts go down to 6.25% and 0%.

### Instructions

This example uses the [uv manager](https://docs.astral.sh/uv/) to manage package dependencies and bootstrap the environment. To install `uv`, follow the instructions [here](https://docs.astral.sh/uv/getting-started/installation/).

The folder contains a Python script, `ibl_download.py`, which downloads the archive of the dataset (229 MB) into a temporary folder and saves the trials of the mouse in the format the workflow reads. You can bootstrap the Python environment and run the script using uv. For this, open a terminal, change to the example directory, and run the script using uv:

```cmd
cd examples/BehavioralModels/PsychometricModelsFitOnline
uv run ibl_download.py
```

Once the script is finished, the trials will be saved as `CSHL_003.csv` inside the `datasets` directory. The file has one row for each trial with a response, in the order the trials took place, and the following columns.

| Column | Description |
| --- | --- |
| `session` | Index of the session, starting at 0 |
| `trial` | Index of the trial within its session |
| `contrast_left` | Contrast of the grating when it is on the left, from 0 to 1, and 0 otherwise |
| `contrast_right` | Contrast of the grating when it is on the right, from 0 to 1, and 0 otherwise |
| `choice_right` | 1 when the mouse reports the right side, 0 when it reports the left side |
| `rewarded` | 1 when the choice is rewarded, 0 otherwise |
| `elapsed_sessions` | Index of the session plus the fraction of the session that precedes the trial |

## Model Specification

On trial $t$ the grating has a contrast $c^L_t$ on the left or a contrast $c^R_t$ on the right, with the other contrast equal to zero. The choice of the mouse is $y_t = 1$ for the right side and $y_t = 0$ for the left side. Both models take the two contrasts and predict the probability $p_t$ that the mouse chooses the right side.

The first model, referred to as the weight model, is a logistic regression with a weight for each side of the screen and a bias, which are the inputs that [Roy et al.](https://doi.org/10.1016/j.neuron.2020.12.004) use to model the same task:

$$
p_t = \sigma\left(w_L \tanh(5 c^L_t) + w_R \tanh(5 c^R_t) + b\right)
$$

Here $\sigma$ is the logistic function. The hyperbolic tangent compresses the high contrasts, so that contrasts of 50% and 100% both give an input close to 1. A mouse that follows the grating has a positive weight $w_R$ and a negative weight $w_L$, which can differ in size, and the bias $b$ is a preference for one side that does not depend on the grating.

The second model, referred to as the psychometric model, is a psychometric function of the signed contrast $x_t = c^R_t - c^L_t$:

$$
p_t = \gamma + (\lambda - \gamma)\,\sigma(\beta x_t + b)
$$

The slope $\beta$ is the sensitivity of the mouse to the contrast and $b$ is the bias. The lower asymptote $\gamma$ and the upper asymptote $\lambda$ are the probabilities of choosing the right side when the grating is clearly visible on the left and on the right, and their distances from 0 and 1 are the lapse rates of the mouse. The model stores the asymptotes as a parameter $a$ with $(\gamma, \lambda) = \sigma(a)$, which keeps them between 0 and 1.

All of the parameters start at zero, except for $a$, which starts at $(-3, 3)$ and gives asymptotes near 0.05 and 0.95. Both models therefore predict a probability of 0.5 for every contrast before the first trial.

The loss of each model on a trial is the binary cross entropy between its prediction and the choice:

$$
\ell_t = -y_t \log p_t - (1 - y_t) \log(1 - p_t)
$$

On each trial, both models predict the choice from the contrasts, the two losses are added together, and one step of stochastic gradient descent with a learning rate of 0.1 updates the parameters. The models share no parameters, so each one is fitted as if it were trained on its own. The step size is constant, which lets the parameters keep following the most recent trials as the behavior of the mouse changes. Each prediction is made before the models are updated with the trial, so the loss measures how well a model predicts choices it has not been fitted to yet. A model that predicts a probability of 0.5 has a loss of $\log 2 \approx 0.69$.

While the sessions only show contrasts of 50% and 100%, the inputs of the weight model are close to $(1, 0)$ or $(0, 1)$, and the data determines the sums $w_L + b$ and $w_R + b$ without separating the weights from the bias. The three parameters can be told apart once the lower contrasts are introduced.

## Workflow

Below is the example workflow.

:::workflow
![Fit Psychometric Models](FitPsychometricModels.bonsai)
:::

The workflow can be broken down into the following sections.

1. `WeightModel` - Creates the weight model with `CreateModule`. `RegisterBuffer` stores the factor of 5 that scales the contrasts as a buffer of the module named `Gain`, and `RegisterParameter` makes a tensor of two zeros and a tensor of one zero the trainable parameters `Weights` and `Bias`. The input, a tensor with the shape (1, 2) holding the left and right contrasts, is multiplied by `Gain` and goes through the hyperbolic tangent, the matrix product with the weights, the addition of the bias and the logistic function. The model is shared through the `WeightModel` subject.
2. `PsychometricModel` - Creates the psychometric model with `CreateModule`. The left contrast is subtracted from the right contrast, and the result is multiplied by the `Slope` parameter, added to the `Bias` parameter and goes through the logistic function. The `Asymptotes` parameter goes through the logistic function as well, and `lerp` interpolates between the lower and the upper asymptote. The model is shared through the `PsychometricModel` subject.
3. `Optimizer` - `CollectParameters` gathers the parameters of both models, and the stochastic gradient descent optimizer is created with those parameters and a learning rate of 0.1. The optimizer is shared through the `Optimizer` subject.
4. `ReplayIblDataset` - `CsvReader` reads the rows of `datasets/CSHL_003.csv` as fast as the workflow processes them. `DelaySubscription` starts the reader three seconds after the workflow, so that every other section is running before the first trial. `ToTensor` converts each row into a tensor, which is shared through the `Trial` subject. `Index` selects the two contrasts of the trial, which `View` reshapes into the input of the models, and the choice of the mouse. They are shared through the `Contrast` and `Choice` subjects.
5. `TrainModel` - Each `Contrast` goes through both models with `Forward`. The prediction of each model is paired with the `Choice` and goes through a `BinaryCrossEntropy` loss, and the two losses are stacked into a single tensor shared through the `Losses` subject. `Backward` computes the gradients of the sum of the losses, `OptimizationStep` updates the parameters of both models, and `ZeroGradient` clears the gradients for the next trial.
6. `Visualizer` - Displays the progress of the fit in a single window, updated every 100 trials. The graphs of the parameters and of the loss have the elapsed sessions on the horizontal axis.
    - `WeightModelParameters` - The bias and the left and right weights of the weight model.
    - `PsychometricModelParameters` - The bias and the slope of the psychometric model in one graph, and its lower and upper asymptotes in another.
    - `PsychometricCurves` - The probability of choosing the right side that each model predicts for 41 signed contrasts between -1 and 1. `ObserveWithNoGradientTracking` evaluates the models without tracking gradients, since the curves are not used for training.
    - `Loss` - The mean loss of each model over the last 100 trials.
