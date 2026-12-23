"""Generate the portable notebook from reviewed source text (no secrets or outputs)."""

import hashlib
from pathlib import Path
from textwrap import dedent

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
files = {str(p.relative_to(ROOT)): p.read_text() for p in sorted((ROOT / "src").glob("*.py"))}
files["configs/config.yaml"] = (ROOT / "configs/config.yaml").read_text()
version = hashlib.sha256(repr(files).encode()).hexdigest()[:16]
book = nb.v4.new_notebook(
    metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "accelerator": "GPU",
    }
)
cells = book.cells


def section(title, explanation, code=None):
    number = 1 + sum(c.cell_type == "markdown" for c in cells)
    cells.append(nb.v4.new_markdown_cell(f"## {number:02d}. {title}\n\n" + explanation))
    if code:
        cells.append(nb.v4.new_code_cell(dedent(code).strip()))


section(
    "Project introduction",
    """# DeepTrace AI
**Explainable deepfake detection and digital media forensics**

Use a fresh Colab GPU runtime and **Run all**. Authorize Drive when prompted. The notebook carries the Python source and needs no GitHub credentials. A CPU runtime automatically runs a small software check using artificial patterns. Its outputs have no evidentiary value.

The GPU path downloads the [DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace) WIKI and InsightFace archives, about 2.85 GB. Use only where your research use is permitted. The publisher card lists OpenRAIL and also mentions Apache 2.0. Rights in source photos may differ. Keep outputs private, including example crops, and review the terms before running. See Song et al., [arXiv:2309.02218](https://arxiv.org/abs/2309.02218).

Manipulated is class **1**. A high score measures model response, never proof of forgery.""",
)
section(
    "Environment detection",
    "Detect the runtime automatically. Kaggle needs internet access and a GPU for the research path.",
    """
import os, sys, subprocess, importlib.util, platform, shutil
from pathlib import Path
COLAB = importlib.util.find_spec("google") is not None and importlib.util.find_spec("google.colab") is not None
KAGGLE = Path("/kaggle/working").is_dir()
BASE = Path("/content") if COLAB else Path("/kaggle/working") if KAGGLE else Path.cwd()
LOCAL = BASE / "deeptrace_data"
print(platform.python_version(), BASE, round(shutil.disk_usage(BASE).free / 2**30,1), "GiB free")
""",
)
section(
    "GPU and CUDA verification",
    "Preserve the provided CUDA build. CPU runs always use fixtures.",
    """
import torch, torchvision
SMOKE = not torch.cuda.is_available() or os.environ.get("DEEPTRACE_SMOKE") == "1"
print(torch.__version__, torchvision.__version__, torch.version.cuda)
print("SOFTWARE TEST ONLY" if SMOKE else torch.cuda.get_device_name(0))
if not SMOKE and shutil.disk_usage(BASE).free < 5 * 2**30:
    raise OSError("Free at least 5 GiB of runtime storage.")
""",
)
requirements = (ROOT / "requirements-colab.txt").read_text()
section(
    "Dependency installation",
    "Install only missing or incompatible research dependencies. Keep the runtime computer vision package when available.",
    """
import importlib.metadata as md
from packaging.requirements import Requirement
specs = %r
needed = []
for line in specs.splitlines():
    if not line or line.startswith("#"): continue
    req = Requirement(line)
    try:
        if md.version(req.name) not in req.specifier: needed.append(line)
    except md.PackageNotFoundError:
        needed.append(line)
if importlib.util.find_spec("cv2") is None: needed.append("opencv-python-headless>=4.9,<5")
if needed: subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])
import cv2
print("OpenCV",cv2.__version__)
"""
    % requirements,
)
section(
    "Persistent storage configuration",
    "Research runs on Colab persist in MyDrive/DeepTrace-AI. Kaggle writes under working. Save a private notebook version with outputs before ending a Kaggle session. Local runtime files can be regenerated.",
    """
STORE = BASE / "DeepTrace-AI"
if COLAB and not SMOKE:
    from google.colab import drive
    drive.mount("/content/drive")
    STORE = Path("/content/drive/MyDrive/DeepTrace-AI")
STORE.mkdir(parents=True, exist_ok=True)
print(STORE)
""",
)
section(
    "Project source loading",
    "The following cell writes the bundled, readable modules to a versioned runtime directory. It has no private repository dependency. The GPU path runs a separate software check before research training.",
    """
SOURCE = BASE / "deeptrace_src_%s"
FILES = %r
for name, text in FILES.items():
    target = SOURCE / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
sys.path.insert(0, str(SOURCE))
for name in list(sys.modules):
    if name == "src" or name.startswith("src."): del sys.modules[name]
from src.experiment import Experiment
from src.models import build, counts
from IPython.display import display, Image as ShowImage
if not SMOKE:
    Experiment(BASE / "preflight", LOCAL, smoke=True).run()
run = Experiment(STORE, LOCAL, smoke=SMOKE)
print(run.cfg)
"""
    % (version, files),
)
cells[-1].metadata = {"jupyter": {"source_hidden": True}}
section(
    "Dataset acquisition",
    "Resume partial downloads, verify SHA-256 and extract a reproducible sample of 4,000 matched pairs. Stop if pairing is ambiguous.",
    "print(run.acquire(), 'records')",
)
section(
    "Dataset verification",
    "Validate decodes and capture fingerprints, quality indicators and face boxes. The software check treats its generated patterns as pre-cropped inputs.",
    "print(run.verify(), run.out)",
)
section(
    "Exploratory data analysis",
    "Review class counts, image dimensions, compression and possible border shortcuts. RGB and intensity figures are written to the run directory.",
    """
print(run.explore())
if not SMOKE:
    for name in ("eda", "channels"): display(ShowImage(filename=str(run.out/f"figures/{name}.png")))
""",
)
section(
    "Leakage-safe dataset splitting",
    "Drop incomplete pairs. Group source, available identity, exact hash and near-duplicate links before the 70/15/15 allocation. Stop on any detected leakage.",
    "display(run.split())",
)
section(
    "Image preprocessing",
    "Use the largest frontal detection with a 20% margin. Inspect a training pair only. All models use RGB and the same ImageNet normalization.",
    """
from src.dataset import crop_image
from src.preprocessing import transform
train = run.df[run.df.split=="train"]
for row in train[train.source == train.iloc[0].source].itertuples():
    crop = crop_image(row)
    print(row.label, transform()(crop).shape)
    if not SMOKE: display(crop.resize((224,224)))
""",
)
section(
    "DataLoader creation",
    "Validate tensor shapes and binary labels. Augment only training batches.",
    "print(run.check_loader())",
)
section(
    "Custom CNN implementation",
    "Four convolution, batch normalization, ReLU and pooling blocks lead to global pooling and one logit.",
    "print(build('cnn'), counts(build('cnn')))",
)
for stage, title, desc in [
    (
        "cnn",
        "CNN training",
        "AdamW, weighted BCE, early stopping and learning-rate reduction use validation loss.",
    ),
    (
        "frozen",
        "Transfer learning",
        "Train the replacement head and preserve the pretrained feature extractor statistics.",
    ),
    (
        "finetune",
        "Fine-tuning",
        "Start from the best frozen stage. Unfreeze the last two feature blocks with BatchNorm fixed.",
    ),
]:
    if stage == "frozen":
        section(
            "EfficientNetB0 implementation",
            "Load and verify torchvision ImageNet weights. The architecture has a single output logit.",
            "print(counts(build('frozen', pretrained=True)))",
        )
    section(
        title,
        desc + " Epoch checkpoints and histories resume automatically for a matching run.",
        f"history = run.train('{stage}')\nprint(len(history), 'epochs complete')",
    )
section(
    "Model comparison",
    "Select by validation ROC-AUC, breaking ties by balanced accuracy. Fit temperature and threshold on validation only.",
    """
validation = run.select()
if not SMOKE:
    display(validation)
    display(ShowImage(filename=str(run.out/"figures/training.png")))
""",
)
section(
    "Final evaluation",
    "Evaluate only the selected model on the locked test split.",
    """
print(run.evaluate(), "held-out records")
if not SMOKE: display(ShowImage(filename=str(run.out/"figures/test.png")))
""",
)
section(
    "Grad-CAM",
    "Explain the predicted class. Flat maps and attention to borders warrant investigation. A heatmap cannot establish an edit.",
    """
examples = run.explain()
if not SMOKE:
    for key in examples: display(ShowImage(filename=str(run.out/f"figures/cam_{key}.png")))
""",
)
section(
    "Robustness testing",
    "Compare 14 controlled changes to a clean reference at the original operating point.",
    """
stress = run.robustness()
if not SMOKE:
    display(stress)
    display(ShowImage(filename=str(run.out/"figures/robustness.png")))
""",
)
section(
    "Error analysis",
    "Review correct and incorrect outcomes, scores near the threshold and errors by file format, category and face count.",
    "errors = run.errors()\nif not SMOKE: print(errors)",
)
section(
    "Checkpoint saving",
    "Verify the inference artifact and all completed training checkpoints, including optimizer and scheduler states.",
    "print(run.check_checkpoints())",
)
section(
    "Results export",
    "The private archive contains trained weights, example figures, metrics, logs and manifests. It excludes the source archives and raw training folders.",
    "archive = run.export()\nprint(archive)",
)
section(
    "Final verification",
    "Check the split again and test archive integrity. For a research run, use the printed Drive path to locate the export. CPU fixture results must never be deployed.",
    "print(run.finish(archive))",
)
for i, c in enumerate(cells):
    c.id = f"deeptrace-{i:02d}"
nb.validate(book)
nb.write(book, ROOT / "notebooks/DeepTrace_AI_Complete.ipynb")
