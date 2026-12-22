# DeepTrace AI engineering log

## Setup
- Inspected the clean initial commit d7c19f3 on work (origin/main) with git status, git log, git branch -avv. Created feature/deeptrace-research.
- Python 3.12.14, AMD EPYC, 3 logical CPUs visible, cgroup quota 2 CPUs and 8 GiB, 7.5 GiB free disk. No NVIDIA runtime found (lscpu, free -h, df -h, cgroup limits, which nvidia-smi).
- Started the isolated environment and dataset access checks. Full training reserved for a GPU. No training results yet.

## Data and dependencies
- Created .venv with python -m venv and installed requirements-dev.txt. pip check passed. torch 2.8.0+cpu and torchvision 0.23.0+cpu imported. CUDA unavailable.
- Queried Hugging Face API and read the OpenRL/DeepFakeFace card and tree. Pinned wiki and insight ZIP lengths, hashes and revision. The signed us.aws.cdn.hf.co redirect failed with HTTP 403 even outside the shell sandbox. The Cloud host permission confirmation did not complete. No research images obtained.
- Retrieved the official EfficientNet-B0 weights from download.pytorch.org and checked their SHA-256. Built source matching, verified extraction, decoding, face screening, EDA and split checks. Next up are training and experimental verification.
