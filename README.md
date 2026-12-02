# High-Resolution 2D Growing Neural Cellular Automaton

This project is an educational continuation of [Neural_Cellular_Automata](https://distill.pub/2020/growing-ca/). It explores a resolution limitation of image-growing Neural Cellular Automata (NCAs): when each cell directly represents output pixels, fine detail is limited by the cellular grid. This version combines a coarse-grid NCA with a coordinate-conditioned SIREN decoder to render detail between cells.

The current working copy focuses on **2D NCA tasks**. It includes a completed GrowingNCA experiment trained on `data/minecraft.png`, its checkpoints and local training records, and image/video outputs.

## Project idea and research context

An NCA is a grid of cells that repeatedly applies the same learned local update rule. Small, local state changes can produce a large-scale image over time, but rendering directly from a coarse cell grid limits the visible detail.

This project uses two components:

1. **GrowingNCA** evolves a low-resolution grid of latent cell states.
2. **SIREN decoder** receives interpolated cell states and local coordinates, and predicts RGBA values at sub-cell locations. This is an LPPN-like local pattern decoder: it produces the visible pattern from local state and position rather than treating each NCA cell as one output pixel.

The research references have different roles:

- [Cells2Pixels](https://cells2pixels.github.io/#growing) describes NCAs combined with a local pattern-producing network (LPPN) to render high-resolution outputs from a coarser NCA state. This is the closest reference for the NCA-plus-local-decoder idea used here.
- [Med-NCA (arXiv:2302.03473)](https://arxiv.org/abs/2302.03473) studies high-resolution medical-image segmentation with a different approach based on downscaled global context and patch-based segmentation. It is related work on high-resolution NCA constraints.
- [SIREN (arXiv:2006.09661)](https://arxiv.org/abs/2006.09661) introduces sinusoidal representation networks for continuous signal representations. The decoder in this project is implemented in [models/siren.py](models/siren.py).

## How this implementation works

For the saved Minecraft growing configuration:

1. The target image is preprocessed to a padded canvas.
2. A 96 × 96 NCA grid evolves, with 32 state channels per cell.
3. The 2D renderer interpolates the cell state and supplies local coordinates to the SIREN decoder.
4. The decoder produces four output channels: red, green, blue, and alpha.
5. The living-cell mask suppresses inactive cells, and the renderer can produce an image or rollout video.

The renderer's scale factor is 8. In this configuration, the padded 96 × 96 cell grid produces a 768 × 768 canvas. The padding is removed from the published no-padding examples below; the NCA itself is not retrained for that crop.

## Current experiment

The active growing configuration is [configs/nca2d/growing.yaml](configs/nca2d/growing.yaml).

| Component | Configuration |
| --- | --- |
| Task | `growing_2d` |
| Target | `data/minecraft.png` (1920 × 1080 RGBA source) |
| NCA | GrowingNCA, 32 channels, hidden width 256 |
| SIREN | 2D coordinates, 64 hidden features, 2 hidden layers, sine activation, 4 RGBA outputs |
| Renderer scale | 8 |
| Target preprocessing | 512 × 512 target canvas, with 128 pixels of additional padding on each side |
| Training | 4,000 epochs × 5 repetitions, batch size 6, Adam, learning rate 0.001 |
| NCA rollout during training | Randomly sampled from 32 to 95 updates per training iteration |
| Logger | Local files in `experiments/`, not Weights & Biases |

The completed run is recorded in `experiments/GrowingNCA-minecraft/run_info.json` with status `FINISHED`. Its checkpoint pair is `model.pth` and `siren.pth`; the numbered checkpoint pairs preserve the five training repetitions. Metrics are in `experiments/GrowingNCA-minecraft/metrics.jsonl`.

### Saved no-padding result

The original test outputs are 768 × 768. The target is resized from 16:9 to 512 × 288, centered within the target canvas, and then the configured 128-pixel outer padding is added. The no-padding result crops this particular target's output to 512 × 288. The crop is specific to the current target and configuration.

For this exact target and config, the PIL crop box `(left, top, right, bottom)` is `(128, 240, 640, 528)`. Recalculate it if the target dimensions, target preprocessing, or configured padding changes.

![GrowingNCA Minecraft output without padding](outputs/minecraft_growth/GrowingNCA-minecraft/GrowingNCA-minecraft_test_no_padding.png)

![GrowingNCA Minecraft rollout animation](outputs/minecraft_growth/GrowingNCA-minecraft/GrowingNCA-minecraft_test_no_padding.gif)

The looping GIF contains the full rollout: 320 frames at 20 FPS (16 seconds), at 512 × 288 resolution.

The original padded mp4 and png outputs are kept in `outputs/minecraft_growth/GrowingNCA-minecraft/`.

## Setup

Run commands from the project root. The existing local environment was verified with Python 3.13.1, PyTorch 2.8.0+cu129, CUDA 12.9, and an NVIDIA GeForce RTX 2060.

Create and activate a virtual environment. The project was verified with Python 3.13.1.

On Linux or macOS (Bash):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file still contains some dependencies from the earlier mesh/3D code and includes GPU-specific package sources. Installation can therefore depend on your operating system and PyTorch/CUDA setup. The current training registry exposes only the 2D tasks, and the 2D GrowingNCA path does not use Kaolin mesh rasterization.

Check the selected PyTorch and CUDA environment (this command works in either shell):

```text
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The growing config specifies `device: "cuda:0"`. If running without a CUDA GPU, change the device in a separate config copy to `cpu`; inference and training will be slower.

## Run the project

### Train a new GrowingNCA

The original config name resolves to the existing `experiments/GrowingNCA-minecraft` folder. `train.py` refuses to train into a folder that already contains `model.pth` unless `--overwrite` is explicitly supplied. **Do not use `--overwrite` if you want to preserve the saved model.**

Instead, copy the config, give it a unique experiment name, and run that copy. On Linux or macOS:

```bash
cp configs/nca2d/growing.yaml configs/nca2d/growing_new.yaml
```

On Windows PowerShell:

```powershell
Copy-Item .\configs\nca2d\growing.yaml .\configs\nca2d\growing_new.yaml
```

In `growing_new.yaml`, change:

```yaml
experiment_name: "GrowingNCA"
```

to a unique name, for example:

```yaml
experiment_name: "GrowingNCA_new"
```

Then train:

```bash
python train.py --config configs/nca2d/growing_new.yaml
```

The target name is appended automatically, so this example writes to a new folder such as `experiments/GrowingNCA_new-minecraft/`. Choose a new experiment name for each separate run.

### Test the existing checkpoint without training

To test the saved checkpoint, copy the config. On Linux or macOS:

```bash
cp configs/nca2d/growing.yaml configs/nca2d/growing_test.yaml
```

On Windows PowerShell:

```powershell
Copy-Item .\configs\nca2d\growing.yaml .\configs\nca2d\growing_test.yaml
```

In the copy, set the existing checkpoint path and disable logging so the test does not alter the saved run's `run_info.json`:

```yaml
experiment_path: "experiments/GrowingNCA-minecraft"

logger:
  backend: disabled
```

Keep `experiment_name: "GrowingNCA"` and the same model/SIREN settings. Run the test with a **new output directory**:

```bash
python train.py --config configs/nca2d/growing_test.yaml --skip-train --test --test-steps 320 --test-video-frames 320 --test-fps 20 --test-output-dir outputs/minecraft_test_new
```

`--skip-train` loads `model.pth` and `siren.pth` from the saved experiment and does not run training or write new checkpoints. The command produces one still image and one video. The test video is about 16 seconds at 20 FPS. Test outputs are placed in a subfolder named after the experiment, for example `outputs/minecraft_test_new/GrowingNCA-minecraft/`.

The test command renders the padded canvas. To remove padding for this specific 1920 × 1080 target and configuration, crop the rendered canvas to the target area; the checked-in no-padding image and video above show the resulting 512 × 288 crop. If you change the target or padding settings, recalculate the crop rather than reusing those bounds.

## Training progress and saved files

Training records are local:

- `experiments/<experiment-name>/metrics.jsonl`: metrics appended during training.
- `experiments/<experiment-name>/run_info.json`: run status and timestamps.
- `experiments/<experiment-name>/model*.pth` and `siren*.pth`: model and decoder checkpoints.
- `experiments/<experiment-name>/images/`: training summary images when emitted.

The current GrowingNCA run uses the local logger; it is **not** automatically uploaded to W&B. To check for a running training process:

Linux or macOS (Bash):

```bash
ps -ef | grep '[p]ython.*train\.py'
```

Windows (PowerShell):

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -match 'train\.py' } |
  Select-Object ProcessId, CommandLine
```

To follow a metrics file while training, use the command for your shell.

Linux or macOS (Bash):

```bash
tail -n 10 -f experiments/GrowingNCA-minecraft/metrics.jsonl
```

Windows (PowerShell):

```powershell
Get-Content .\experiments\GrowingNCA-minecraft\metrics.jsonl -Tail 10 -Wait
```

## Project structure

```text
train.py
configs/
  nca2d/
    growing.yaml
data/
  minecraft.png
models/
  nca2d.py
  siren.py
training/
  common.py
  tasks/
    growing_2d.py
    texture_2d.py
    registry.py
losses/
utils/
logger/
experiments/
  GrowingNCA-minecraft/
outputs/
  minecraft_growth/
  minecraft_growth_no_padding/
```


## References

1. [rravii/Neural_Cellular_Automata](https://github.com/rravii/Neural_Cellular_Automata) — the project this work continues.
2. Mordvintsev et al. (2020), [Growing Neural Cellular Automata: A Differentiable Model of Morphogenesis](https://distill.pub/2020/growing-ca/).
3. Kalkhof, González, and Mukhopadhyay (2023), [Med-NCA: Robust and Lightweight Segmentation with Neural Cellular Automata](https://arxiv.org/abs/2302.03473).
4. Pajouheshgar et al., [Neural Cellular Automata: From Cells to Pixels](https://arxiv.org/abs/2506.22899) and [project page](https://cells2pixels.github.io/#growing).
5. Sitzmann et al. (2020), [Implicit Neural Representations with Periodic Activation Functions](https://arxiv.org/abs/2006.09661).

This project is an independent educational implementation and does not claim authorship of the cited methods.
