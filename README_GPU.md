AMD GPU (ROCm) notes

If you have an AMD GPU, install a PyTorch build compatible with ROCm. Official ROCm builds are available from PyTorch for supported Linux distributions. On Windows, AMD GPU support is limited; consider training on CPU or using a Linux/WSL2 environment that supports ROCm.

Suggested links:
- https://pytorch.org/get-started/locally/
- ROCm docs: https://rocm.docs.amd.com/

Detailed guidance (practical):

1) Preferred (Linux with ROCm support)
- Verify your GPU and OS are supported by ROCm. See ROCm docs for supported GPUs and distros.
- Install ROCm system packages following AMD instructions.
- Install PyTorch built for ROCm. Example (adjust rocm version to match your ROCm install):

  # using pip (example for ROCm 5.4.2, check pytorch.org for exact index-url)
  python -m pip install --upgrade pip
  python -m pip install --pre "torch==2.2.0" --index-url https://download.pytorch.org/whl/rocm5.4.2
  python -m pip install torchvision --index-url https://download.pytorch.org/whl/rocm5.4.2

  # or using conda (if available):
  conda create -n pytorch_rocm python=3.10 -y
  conda activate pytorch_rocm
  conda install pytorch torchvision -c pytorch -c conda-forge  # follow instructions on pytorch.org for ROCm channel

- Then install the Python requirements for this repo:

  pip install -r requirements.txt

2) Windows users with AMD GPU
- Native ROCm on Windows is not generally available. Options:
  - Use CPU-only PyTorch on Windows (pip install torch) and train on CPU.
  - Install WSL2 (Windows Subsystem for Linux), then install an Ubuntu distribution and follow the Linux/ROCm instructions above (ROCm on WSL may have hardware and driver limitations).
  - Use a cloud VM with ROCm-enabled GPUs (e.g., certain AMD instances) or an NVIDIA GPU instance if available.

3) Quick CPU-only install (fast, works on any system)

  python -m pip install -U pip
  pip install numpy opencv-python Pillow
  # install CPU-only torch from PyPI (note: may install a CPU build)
  pip install torch torchvision
  pip install torchinfo

Notes and caveats:
- Always check https://pytorch.org/get-started/locally/ and choose the correct OS, package manager, Python version and (ROCm/CUDA/CPU) build.
- The exact pip index-url for ROCm wheels changes with PyTorch and ROCm versions; use the command generator on pytorch.org for up-to-date commands.
- If you run into driver/compatibility issues on AMD, consider training on CPU for development and using an appropriate Linux machine with ROCm for heavy runs.

If you want, I can generate a small shell script or a WSL2-ready instruction set customized for your Windows + AMD environment — tell me if you prefer automated steps or manual guidance.
