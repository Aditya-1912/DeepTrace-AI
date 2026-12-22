# DeepTrace AI

**Explainable deepfake detection and digital media forensics using deep learning and transfer learning**

Can a face classifier distinguish an original photo from an InsightFace edit of the same source after both have been resized or recompressed? DeepTrace compares a small CNN against two stages of an ImageNet EfficientNet-B0 model. It keeps source pairs together, explains decisions with Grad-CAM and measures degradation on held-out images.

[Colab notebook](notebooks/DeepTrace_AI_Complete.ipynb) · [GPU setup](docs/COLAB_SETUP.md) · [Dataset](docs/DATASET.md) · [Audit](docs/FINAL_AUDIT.md) · [Engineering log](PROJECT_PROGRESS.md)

![DeepTrace AI home page with the unavailable-model notice](assets/home.png)

## Evidence so far

The CPU workflow ran end to end on software fixtures, including all three training stages, checkpoint recovery, validation, evaluation, attribution, stress testing and ZIP verification. The app supports face previews immediately. It rejects fixture checkpoints.

**Research training is pending.** The Cloud host could read the publisher’s metadata but blocked the archive CDN. No research accuracy, selected production model or forensic capability has been established. Scores from future research runs must be interpreted in the context of their data and operating threshold.

| Implemented model | Total parameters | Trainable | CPU software check |
|---|---:|---:|---|
| Four-block CNN | 421,921 | 421,921 | One epoch |
| EfficientNet-B0, frozen features | 4,008,829 | 1,281 | One epoch |
| EfficientNet-B0, final two blocks unfrozen with fixed BatchNorm | 4,008,829 | 1,122,865 | One epoch |

## Start in the cloud

1. Review the [research-use caveats](docs/DATASET.md). Save the [self-contained notebook](notebooks/DeepTrace_AI_Complete.ipynb) and open [Google Colab](https://colab.research.google.com/). Choose **File → Upload notebook**. No GitHub token or source checkout is required.
2. Select **Runtime → Change runtime type → T4 GPU** if available for free. Choose **Runtime → Run all** and authorize Google Drive. CPU mode automatically uses test patterns only.
3. A successful GPU run writes a private archive under `MyDrive/DeepTrace-AI/dff-<id>/exports/`. See [resume and Kaggle details](docs/COLAB_SETUP.md). Keep the archive private since example figures can contain faces.

## Reproduce the software checks

These commands target a Linux x86-64 Cloud machine running Python 3.12. The notebook has a separate dependency path for CUDA.

```bash
python -m venv .venv
source .venv/bin/activate
export TORCH_HOME="$PWD/.cache/torch"
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m src.experiment --smoke
python scripts/verify_notebook.py
streamlit run app.py --server.port 8501
```

The first smoke run needs access to download.pytorch.org for the hash-verified ImageNet weights. Use a writable TORCH_HOME if the default cache is read-only. With the unconfigured app running, execute `python scripts/browser_check.py` in a second activated terminal. Use installed Chromium or install Playwright's browser with `python -m playwright install chromium`. The normal pytest suite needs no internet.

To serve a trusted, extracted research run, set the environment variable `DEEPTRACE_RUN` to the folder containing checkpoints, results and figures. Start Streamlit again. The default configuration has no detector. [Deployment and privacy](docs/DEPLOYMENT.md) describes what to ship.

## Method

```mermaid
flowchart LR
  A[WIKI and InsightFace] --> B[Verify and match sources]
  B --> C[Inspect faces and duplicates]
  C --> D[Group and split]
  D --> E[Train CNN and EfficientNet]
  E --> F[Validation selection and calibration]
  F --> G[Locked test and robustness]
  F --> H[Detector checkpoint]
  I[Image or sampled frame] --> J[Validate and crop]
  J --> H
  H --> K[Score and Grad-CAM]
  K --> L[Streamlit and JSON report]
```

The stack uses PyTorch, torchvision, OpenCV, Pillow, NumPy, pandas, SciPy, scikit-learn, Matplotlib, seaborn, Plotly, PyYAML, requests, tqdm and Streamlit. Configuration lives in [config.yaml](configs/config.yaml). The [notebook builder](scripts/build_notebook.py) bundles the same Python modules used by the app and CLI. Regenerate the notebook after editing src or the configuration and rerun verification.

## Read more

- [Architecture](docs/ARCHITECTURE.md) and [experiment protocol](docs/EXPERIMENTS.md)
- [Model card](docs/MODEL_CARD.md) and [limitations](docs/LIMITATIONS.md)
- [Interview guide](docs/INTERVIEW_PREPARATION.md) and [resume bullets](docs/RESUME_DESCRIPTION.md)

Only process authorized media. Grad-CAM indicates influential regions. Neither a heatmap nor a classifier score establishes authenticity or intent.
