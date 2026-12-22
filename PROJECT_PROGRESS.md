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

## App and regression checks
- Launched streamlit run app.py --server.port 8501 --server.address 0.0.0.0. Health checks passed on loopback and the local network interface. No configured HTTP preview portal. Did not publish.
- Ran scripts/browser_check.py with headless Chromium. All six pages rendered. Tested a corrupt image, face preview with Matplotlib's public sample, a 13-frame video preview, mobile and desktop layouts. Corrected nav alignment, card spacing and artwork after inspecting screenshots.
- Initial data tests found one reversed expected tuple. The detection function emits later index first. Corrected the ordering assertion and rechecked near-pair membership. First complete suite passed 38 tests including interruption and exact CPU replay.
- Removed an all-null JPEG aggregation warning for PNG fixtures. Added stricter video signatures, cross-view pHash grouping and propagation of OOM-reduced batch sizes into subsequent stages. Final audit in progress.

## Final verification and handoff

- Added an independent-manifest evaluation path and overlap rejection. No independent real dataset was available. Implemented restricted serving bundles for ephemeral hosts. Tested bundle contents, invalid hashes, extraction allowlist and dynamic performance tables with isolated fixtures.
- Created a second virtual environment from scratch under workspace scratch. Ran python -m pip install --no-cache-dir -r requirements-dev.txt, python -m pip check, ruff check . and ruff format --check . successfully. The smoke CLI fetched and verified ImageNet weights into a fresh Torch cache.
- python -m pytest -q passed 45 tests in each environment. A multi-threaded fork warning in the two-worker test prompted a change to spawn and importable records. Final tests had no warnings. A separate Jupyter check exercised two workers and produced a 4×3×224×224 batch.
- python scripts/build_notebook.py followed by python scripts/verify_notebook.py passed. The final fixture ID is smoke-24c2a9f284c52c20. The 47-member export passed its ZIP checks. All best checkpoint tensors matched the independent clean-environment CLI run exactly.
- python scripts/browser_check.py passed the final Chromium checks on all pages. python -m scripts.benchmark runs/smoke-24c2a9f284c52c20 produced the CPU timing CSV. The final audit and portfolio materials include 45 interview questions and three resume bullets.
- Current state is ready for code review. No remote write, public deployment or paid service was used. The only model artifacts in this workspace are ImageNet weights and ignored software-test checkpoints. No scoring model is enabled in the app.
- Remaining work requires dataset access and confirmed usage rights, a GPU runtime, Drive authorization for persistent Colab training, research evaluation, independent data and any later hosting approval. See docs/COLAB_SETUP.md and docs/FINAL_AUDIT.md.
