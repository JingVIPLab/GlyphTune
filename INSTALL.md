# Installation

The reference environment uses Linux x86-64, Python 3.10, an NVIDIA GPU, PyTorch 1.12.1 with CUDA 11.3, and the CUDA 11.8 toolkit to build DiffVG. Install the NVIDIA driver and CUDA toolkit with `nvcc` first. On Ubuntu 22.04, install the remaining system dependencies with `sudo apt-get install build-essential git libcairo2 python3.10-dev python3.10-venv`.

## Python environment and DiffVG

Run these commands from the GlyphTune repository root. The PyTorch and torchvision versions match the [PyTorch CUDA 11.3 installation instructions](https://pytorch.org/get-started/previous-versions/#v1121).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==1.12.1+cu113' 'torchvision==0.13.1+cu113' \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install 'cmake==3.22.1' 'setuptools==80.9.0' wheel
python -m pip install --no-build-isolation -r requirements.txt

git clone https://github.com/BachiLi/diffvg.git ../diffvg
git -C ../diffvg checkout 85802a71fbcc72d79cb75716eb4da4392fd09532
git -C ../diffvg submodule update --init pybind11
DIFFVG_CUDA=1 python -m pip install --no-build-isolation ../diffvg
```

The pinned setuptools provides `pkg_resources` for the CLIP installer. DiffVG uses the CUDA toolkit's Thrust headers for the CUDA build. If you have multiple toolkits, set `CUDA_BIN_PATH` to the CUDA 11.8 installation directory and put its `bin` directory on `PATH` before building DiffVG. The shipped demo uses PyTorch attention with xFormers disabled.

Check that PyTorch sees the GPU and the DiffVG extension imports before downloading the checkpoint.

```bash
python -c 'import torch, pydiffvg; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python svgdreamer.py x=ink_demo --cfg job
```

## Stable Diffusion 2.1 Base

GlyphTune uses a local Diffusers directory. If you already have a compatible Stable Diffusion 2.1 Base snapshot, set `export GLYPHTUNE_MODEL=/absolute/path/to/your/diffusers-directory`. The directory should contain `model_index.json` and the model component subdirectories.

To download the [SD 2.1 Base community mirror](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955), review its model terms and run the following command. It fetches the Diffusers configs and SafeTensors weights into the demo's default local directory.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="sd2-community/stable-diffusion-2-1-base",
    revision="4e63672c03103b6c636b8fb4119ba982469b2955",
    local_dir="checkpoints/sd21b",
    allow_patterns=[
        "model_index.json",
        "feature_extractor/*.json",
        "scheduler/*.json",
        "text_encoder/*.json",
        "text_encoder/model.safetensors",
        "tokenizer/*",
        "unet/*.json",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/*.json",
        "vae/diffusion_pytorch_model.safetensors",
    ],
)
PY
```

Return to the [quick start](README.md#quick-start) to generate the demo.
