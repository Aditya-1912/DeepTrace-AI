# DeepTrace AI

DeepTrace AI studies facial manipulation in photographs and sampled video frames. The Streamlit app shows the selected face, a model score, a Grad-CAM overlay and a downloadable JSON report. Its evaluation dashboard compares three training stages and shows which image transformations cause the most errors.

[Dashboard](assets/performance.png) · [Experiments](docs/EXPERIMENTS.md) · [Model card](docs/MODEL_CARD.md) · [Dataset](docs/DATASET.md) · [Audit](docs/FINAL_AUDIT.md) · [Engineering log](PROJECT_PROGRESS.md)

## Project files

**[Download the runnable project ZIP](downloads/DeepTrace-AI.zip)** · [All downloads and checksums](downloads/README.md) · [Results ZIP](downloads/DeepTrace-Results.zip) · [Study pack ZIP](downloads/DeepTrace-Study-Pack.zip)

On a ZIP file page, choose **Download raw file**. To get the latest repository with all archived versions, use **Code → Download ZIP** on `main`.

| What you need | Open these files |
|---|---|
| Application and model | [Streamlit app](app.py) · [Trained detector](model/checkpoints/detector.pt) · [Setup guide](docs/DEPLOYMENT.md) |
| Training and examples | [Complete Colab notebook](notebooks/DeepTrace_AI_Complete.ipynb) · [Image-pair recovery notebook](notebooks/DeepTrace-Get-Images.ipynb) · [Recovery notebook and scores ZIP](downloads/DeepTrace-Image-Pairs-Recovery.zip) |
| Research and study | [Full report](docs/REPORT.md) · [Two-page PDF](pdf/DeepTrace-Study.pdf) · [Model card](docs/MODEL_CARD.md) |
| Interview preparation | [Pitches and 18 questions](docs/INTERVIEW.md) · [45 technical questions](docs/INTERVIEW_PREPARATION.md) · [Résumé bullets](docs/RESUME_DESCRIPTION.md) |
| Saved experiment | [Validation](model/results/validation.csv) · [630-image test](model/results/test.csv) · [Robustness](model/results/robustness.csv) · [Errors](model/results/errors.csv) · [Figures](model/figures/) · [Run details](model/results/provenance.json) |
| Reproduction check | [40-image predictions](evaluation/DeepTrace-Test-Results.csv) · [Verification notes](docs/FINAL_AUDIT.md) |

## Run from a fresh clone

The private repository includes the [trained detector](model/checkpoints/detector.pt), [evaluation tables](model/results), [figures](model/figures) and their [checksums](model/SHA256SUMS). **No separate ZIP, model token, Drive mount or retraining is needed to run the app.** Keep the repository private because the trained weights are in Git history.

Use a GitHub account with access to this repository. These commands were tested on Linux x86-64 with Python 3.12 and Bash.

```bash
git clone https://github.com/Aditya-1912/DeepTrace-AI.git
cd DeepTrace-AI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.verify_model
python -m streamlit run app.py --server.port 8501
```

Open [localhost:8501](http://localhost:8501). Look for **Research model loaded** and open **Model Performance**. The verification command checks the exported files, reads the saved 513/630 result and scores a local sample photo. Once dependencies are installed the default app works offline.

| Goal | Where to start |
|---|---|
| Deploy the private app | [Streamlit setup](docs/DEPLOYMENT.md#private-streamlit-deployment) using `main` and `app.py` |
| Get the same image pairs again | Open [DeepTrace-Get-Images.ipynb](notebooks/DeepTrace-Get-Images.ipynb) in Colab on CPU and choose **Run all** |
| Recheck 40 held-out images | [Run the sample evaluation](#recheck-the-20-test-pairs) |
| Train a new model | [Run the complete notebook](#reproduce-training-on-a-free-gpu) on a GPU |

![Home page with the research model loaded](assets/home.png)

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

## Recheck the 20 test pairs

For authorized research, review the [dataset terms](docs/DATASET.md). Choose one command from the repository root with the environment active.

```bash
# Without a saved ZIP, fetch the pinned WIKI and InsightFace archives (~2.85 GB).
python -m scripts.evaluate_pairs --download

# Or use the default pair export from the CPU notebook.
python -m scripts.evaluate_pairs --zip /path/to/DeepTrace-Image-Pairs.zip
```

Both paths check the exact bytes of the 40 test images against [the sample index](configs/sample_pairs.csv), ignore training images and write `runs/pairs/predictions.csv` locally. The [pair notebook](notebooks/DeepTrace-Get-Images.ipynb) can recover the 30 original pairs without the old Drive folder. It asks the publisher for partial downloads where available. Both recovery paths require access to the original source if no local copy exists.

In the [saved 40-image check](evaluation/DeepTrace-Test-Results.csv), the model classified **34 of 40** correctly at the original 32.85% threshold. It detected 19 of 20 edits and flagged 5 of 20 originals. The 40 images are part of the 630-image test split. Use the full 81.43% result when describing benchmark accuracy.

## Reproduce training on a free GPU

1. Review the [research-use caveats](docs/DATASET.md). Save the [self-contained notebook](notebooks/DeepTrace_AI_Complete.ipynb) and open [Google Colab](https://colab.research.google.com/). Choose **File → Upload notebook**. No GitHub token or source checkout is required.
2. Select **Runtime → Change runtime type → T4 GPU** if available for free. Choose **Runtime → Run all** and authorize Google Drive. CPU mode automatically uses test patterns only.
3. A successful GPU run writes a private archive under `MyDrive/DeepTrace-AI/dff-<id>/exports/`. See [resume and Kaggle details](docs/COLAB_SETUP.md). Keep the archive private since example figures can contain faces. The repository preserves the selected model and training recipe. Exact training resumption requires the original private checkpoints. Results can vary with hardware and library versions.

## Reproduce the software checks

Use the activated Python 3.12 environment from the quick start. The notebook has its own CUDA setup.

```bash
export TORCH_HOME="$PWD/.cache/torch"
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m src.experiment --smoke
python scripts/verify_notebook.py
streamlit run app.py --server.port 8501
```

The first smoke run needs access to download.pytorch.org for the hash-verified ImageNet weights. Use a writable TORCH_HOME if the default cache is read-only. In a second activated terminal, run `python -m scripts.check_trained_app` to check image and video reports against direct CPU inference. Use installed Chromium or install Playwright's browser with `python -m playwright install chromium`. The normal pytest suite needs no internet.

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
