# Running Inference using a Torch Hub Model

In the following example, you will see how to run inference using a model downloaded directly from [torch hub](https://pytorch.org/hub/). The model we will be using is called the `MiDaS` model, which takes 2D images in RGB space and converts them into 1D images representing depth. More information about this model can be found [here](https://pytorch.org/hub/intelisl_midas_v2/).

### Instructions

This example uses the [uv manager](https://docs.astral.sh/uv/) to manage package dependencies and bootstrap the environment. To install `uv`, follow the instructions [here](https://docs.astral.sh/uv/getting-started/installation/).

The folder contains a Python script which uses the [PyTorch](https://pytorch.org) library. The python script, `torchhub_download.py`, is designed to automatically download the `MiDaS` PyTorch model from the web and place it into the correct folder for the Bonsai workflow. You can bootstrap the Python environment and run the script using uv. For this, open a terminal, change to the example directory, and run the script using uv:

```cmd
cd examples/NeuralNetworks/DepthImageProcessing/TorchHubDepthInferenceFromStereo
uv run torchhub_download.py
```

Once the script is finished, the model will be saved as `MiDaS_small.pt` inside the `models` directory.

### Workflow

Below is the example workflow.

:::workflow
![Torch Hub Model](TorchHubModel.bonsai)
:::

The workflow can be broken down into the following sections.

1. `Device` - `InitializeTorchDevice` selects the device the model runs on, which is shared through the `Device` subject.
2. `DepthModel` - Creates the model with `CreateModule`, which builds a single module that takes an image from the camera and returns a depth image. `SetModuleAttributes` moves the module to the device. `LoadScriptModule` loads the `MiDaS` model from `models/MiDaS_small.pt`, and `RegisterModule` makes it a part of the module. Each image is converted into a `Tensor` on the device of the module, goes through the `MiDaS` model with `Forward`, and the result is converted back into an image. `ObserveWithNoGradientTracking` runs these steps without tracking gradients, since the model is only used for inference. `SetTrainingMode` puts the module in evaluation mode, and the module is shared through the `DepthModel` subject.
3. Inference - The `CameraCapture` node grabs frames from the camera, and each frame goes through the model with `Forward`.

Currently, this example runs on the CPU. To run this example on the GPU, follow the instructions for GPU installation, select the `InitializeTorchDevice` node, and set the `DeviceType` to CUDA.
