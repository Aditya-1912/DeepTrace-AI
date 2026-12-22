# DeepTrace AI engineering log

## Setup
- Inspected the clean initial commit d7c19f3 on work (origin/main) with git status, git log, git branch -avv. Created feature/deeptrace-research.
- Python 3.12.14, AMD EPYC, 3 logical CPUs visible, cgroup quota 2 CPUs and 8 GiB, 7.5 GiB free disk. No NVIDIA runtime found (lscpu, free -h, df -h, cgroup limits, which nvidia-smi).
- Started the isolated environment and dataset access checks. Full training reserved for a GPU. No training results yet.

## Data and dependencies
- Created .venv with python -m venv and installed requirements-dev.txt. pip check passed. torch 2.8.0+cpu and torchvision 0.23.0+cpu imported. CUDA unavailable.
- Queried Hugging Face API and read the OpenRL/DeepFakeFace card and tree. Pinned wiki and insight ZIP lengths, hashes and revision. The signed us.aws.cdn.hf.co redirect failed with HTTP 403 even outside the shell sandbox. The Cloud host permission confirmation did not complete. No research images obtained.
- Retrieved the official EfficientNet-B0 weights from download.pytorch.org and checked their SHA-256. Built source matching, verified extraction, decoding, face screening, EDA and split checks. Next up are training and experimental verification.

## Training and notebook
- Added the three training stages, validation-only comparison and calibration, held-out evaluation, signed Grad-CAM, error analysis and 14 controlled perturbations. Measured total/trainable parameter counts with src.models.counts.
- Ran one CPU epoch per stage on 30 test patterns (22/4/4). Loaded verified ImageNet parameters for the frozen stage and the best frozen checkpoint for fine-tuning. Repeated fit to check completed-stage recovery.
- python -m src.experiment --smoke produced and re-opened a fixture export. python scripts/build_notebook.py and python scripts/verify_notebook.py validated 25 sections, executed all 24 code cells in a new kernel and checked ZIP contents. No research metrics or GPU claims. Next up are video, UI and tests.
