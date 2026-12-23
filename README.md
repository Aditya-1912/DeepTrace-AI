# DeepTrace AI

DeepTrace AI studies facial manipulation in photographs and sampled video frames. The Streamlit app shows the selected face, a model score, a Grad-CAM overlay and a downloadable JSON report. Its evaluation dashboard compares three training stages and shows which image transformations cause the most errors.

[Dashboard](assets/performance.png) · [Experiments](docs/EXPERIMENTS.md) · [Model card](docs/MODEL_CARD.md) · [Dataset](docs/DATASET.md) · [Audit](docs/FINAL_AUDIT.md) · [Engineering log](PROJECT_PROGRESS.md)

## Results on DeepFakeFace

The fine-tuned EfficientNet-B0 classified **513 of 630 held-out images correctly (81.43%)**. It detected 285 of 315 InsightFace edits and flagged 87 of 315 WIKI originals. The false positive rate of **27.62%** makes independent review important, especially when manipulation is rare.

| Held-out ROC-AUC | F1 | Recall | Precision | Specificity |
|---:|---:|---:|---:|---:|
| 0.904 | 82.97% | 90.48% | 76.61% | 72.38% |

![DeepTrace AI test dashboard with the four confusion counts and error rates](assets/performance.png)

The Colab run used **632 validation images** to select the model and fit temperature scaling and a decision threshold. Only the selected stage was evaluated on the test split.

| Training stage | Trainable parameters | Validation ROC-AUC | Validation accuracy |
|---|---:|---:|---:|
| Four-block CNN | 421,921 | 0.735 | 68.67% |
| EfficientNet-B0 with frozen backbone | 1,281 | 0.838 | 76.42% |
| EfficientNet-B0 with final two blocks fine-tuned | 1,122,865 | **0.909** | **82.75%** |

Of 14 controlled transformations, Gaussian blur produced the largest accuracy drop, from 81.43% to 67.78%. See [all conditions and error analysis](docs/EXPERIMENTS.md). Results come from the checked Colab export for run `dff-1edfb4ccdddc1cf6`. They cover detectable faces in one image dataset. The video feature averages sampled frame scores and has no separate accuracy estimate.

## Run the app

For Streamlit Community Cloud, follow the [private release setup](docs/DEPLOYMENT.md#private-streamlit-deployment). The app can load the pinned `model-v1` release with a repository-scoped read-only token stored in Streamlit Secrets. The model stays outside Git history.

### Local CPU setup

Use Python 3.12 on Linux x86-64. The [private package](docs/DEPLOYMENT.md) already contains the verified detector and results. The source repository excludes those files. To enable scoring from a source checkout, place the trusted `serving.zip` and `serving.sha256` side by side in `private/`. Leave the ZIP intact. With no detector, the app offers previews and face detection.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8501
```

Open the local URL printed by Streamlit. Check for **Research model loaded**, then choose **Model Performance** or try an authorized image. CPU inference needs no Colab session or Drive mount.

![Home page with the research model loaded](assets/home.png)

## Reproduce training on a free GPU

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

The first smoke run needs access to download.pytorch.org for the hash-verified ImageNet weights. Use a writable TORCH_HOME if the default cache is read-only. In a second activated terminal, run `python -m scripts.check_trained_app` for the local private package or `python scripts/browser_check.py` for a source-only app without a detector. Use installed Chromium or install Playwright's browser with `python -m playwright install chromium`. The normal pytest suite needs no internet.

To serve a trusted, extracted research run, set the environment variable `DEEPTRACE_RUN` to the folder containing checkpoints, results and figures. Start Streamlit again. [Deployment and privacy](docs/DEPLOYMENT.md) describes what to ship.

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
