# DeepTrace AI engineering log

**Current status** — The Colab research checkpoint is integrated and verified on CPU. The last section covers the handoff. Earlier entries describe development before the model was available.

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

## Colab handoff and integration
- Received the user's serving.zip and serving.sha256. The submitted ZIP had an extra copy of the checksum and different ZIP platform metadata. Its SHA-256 differed. Repacked the 12 unchanged payloads with the original Python ZIP metadata and verified an exact match to the separately supplied digest before loading the checkpoint. The original uploads are untouched.
- Verified run dff-1edfb4ccdddc1cf6 (Tesla T4), non-fixture checkpoint, source fingerprint, selected stage, calibration and supplied CSVs. Preserved the original training modules so the source fingerprint remains reproducible. The archived exports, weights and local private folder stay outside Git.
- Added local SHA-256 verification and restricted extraction in dashboard/bundle.py. Dashboard checks the three validation stages, winning threshold, confusion counts, classification metrics, robustness deltas and grouped error totals. Added a performance summary, model comparison, interactive perturbation view and group diagnostics.
- Started Streamlit on port 8501. Ran python -m scripts.check_trained_app in headless Chromium. Both downloaded JSON reports matched direct CPU inference, including all 12 sampled frame scores. A blank image yielded no score. Checked Grad-CAM overlays and frame switching with a public Matplotlib sample and a repeated-frame test MP4. Dashboard checks passed at widths of 390, 820 and 1,440 pixels.
- Added negative tests for archive and evaluation failures. python -m pytest -q passed 50 tests in each of the development and clean virtual environments. python -m pip check passed in both. Updating research documentation and preparing separate source and private packages.
- Re-ran python scripts/verify_notebook.py. The unmodified self-contained notebook passed all 24 code cells in a fresh CPU software-test kernel. The research result was imported from Colab without retraining or retuning. Test accuracy 81.43%, recall 90.48%, ROC-AUC 0.904. The 14 transformations include a decline to 67.78% accuracy with Gaussian blur.
- Built a source-only ZIP with git archive and a private copy containing the two verified serving files. Extracted them into separate temporary directories. Ran scripts/browser_check.py on the source package and python -m scripts.check_trained_app on the private one. Both passed. With a deliberately altered checksum in an isolated copy, scoring and the performance tables remained disabled.
- Updated README, deployment instructions, experiment results, model card, dataset notes, interview answers and resume bullets. Release remains on feature/deeptrace-research. No external write, deployment or purchase. No further GPU training is required for this app.
- Remaining research work includes auditing the full private split and exclusion manifests and validating the locked detector against independent authorized media. No measured video accuracy is available. The local Streamlit app uses port 8501. Hosting would require a separate authorization and a trusted private artifact location.

## Private GitHub release integration
- Confirmed the original pull request merged into main at 010c3e1. Started feature/private-release-loader from this exact tree. Checked the private repository, 12 serving members, CRCs, file sizes, model digest and full archive digest.
- Created and pushed the annotated model-v1 tag at 010c3e1 with the expected archive SHA-256. The Cloud workspace rejected release creation over its API with HTTP 403. The tag contains no weights. Creating a release and attaching the verified serving.zip requires a repository owner session. The app expects the published asset, not a source archive.
- Added dashboard/release.py, integrated Streamlit Secrets and documented the deployment settings. The app uses a fixed GitHub repository, tag and digest. It omits authorization on signed storage requests, limits bytes during download and verifies payloads before loading. The training modules and notebook are unchanged.
- python -m pytest -q passed 70 tests. ruff check ., ruff format --check . and python -m pip check passed. A headless Chromium run used a temporary source tree without a private folder, a dummy secret, simulated GitHub responses and the verified ZIP. Only one download occurred. Both JSON reports matched direct CPU inference. Live GitHub asset retrieval and Community Cloud deployment still require independent verification.

## Reproducing the project from a private clone

- GitHub main at 010c3e1 lacked the private release loader from c3a3a6e. Started feature/reproducible-setup on the latter revision to preserve both histories.
- With the owner's approval, included the selected inference checkpoint and 11 aggregate evaluation files from the verified export. Pinned the manifest digest, restricted the Git exceptions to the exact serving files and kept the repository private. Raw media, resumable training checkpoints, credentials and Drive archives remain excluded.
- The app now checks the bundled files before consulting any legacy release token. A damaged bundle disables scoring. The offline check confirmed the saved totals, loaded the CPU detector and scored a Matplotlib sample. The release and bundled-model test suites passed.

### Matched-image recovery

- Added a standalone CPU notebook with a hash index for the original 30 matched pairs. The default path uses the publisher archives without mounting Drive. It can still sample from a private split on request. No source filenames, photos or per-image predictions are in the index.
- Reconstructed all 60 images byte-for-byte using local archive fixtures made from the supplied pairs. Local network policy blocked the publisher's redirected archive requests. Live retrieval could not be confirmed here.
- Added an evaluation command that verifies each test image against the fixed index. Fresh CPU inference reproduced all 40 original Colab decisions. The detector correctly classified 15 of 20 originals and 19 of 20 edits. These are a subset of the 630-image benchmark.

### Fresh GitHub clone checks

- Cloned feature/reproducible-setup at 0c517c6 into a separate directory without private/, data/, runs/ or Streamlit secrets. Used a separate Python 3.12.14 environment with the pinned CPU dependencies. pip check, Ruff lint and formatting, the offline model check and 75 tests passed.
- Executed all 24 code cells in the training notebook and all three CLI training stages on CPU test patterns with the cached ImageNet weights. No new GPU training or evaluation on the full publisher dataset took place.
- Tested the cloned app in headless Chromium on loopback. The image and MP4 reports matched direct CPU inference. The dashboard passed all four tab checks and three viewport widths. A separate Streamlit AppTest submitted all 40 held-out sample images and matched the Colab classifications and the local detector's displayed scores. The hosted Streamlit deployment was unchanged.

## Repository and archive verification

- Compared GitHub main at `741c4e0` with the project exports. It had the runnable model, notebooks, reports, PDF, both interview guides and aggregate results. The download archives and the per-image sample CSV were missing.
- Validated the original ZIPs against their historical Git revisions. Confirmed that the legacy private package adds exactly the verified serving ZIP and checksum. Preserved the three earlier versions separately under [downloads/legacy](downloads/legacy/).
- Replayed the 40 test images on CPU. Each prediction, displayed score and confusion outcome matched the [saved comparison](evaluation/DeepTrace-Test-Results.csv). The comparison uses pair numbers and class labels in place of the original filenames. The raw photos, original media filenames, full training archives and credentials remain outside Git.
- Built the [runnable project ZIP](downloads/DeepTrace-AI.zip) from revision `38f315c`. Extracted it into an empty directory and verified the saved model and sample prediction without Drive, local serving files or a GitHub model token. The dependency check and all 75 tests passed. Separate study, results, recovery and serving packages are indexed in [downloads](downloads/README.md).
