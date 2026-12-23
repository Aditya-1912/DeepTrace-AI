"""Shared notebook and command-line orchestration."""

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import torchvision

from .config import ROOT, STAGES, config
from .dataset import inspect, loader, retained
from .download_data import acquire
from .eda import explore
from .evaluate import compare, error_analysis, examples, final_test
from .inference import load_detector
from .robustness import robustness
from .splitting import audit, split
from .train import fit
from .utils import atomic, digest, load_pt, save_json, seed_all


class Experiment:
    def __init__(self, storage, local, smoke=False):
        self.cfg = config(smoke)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not smoke and self.device.type != "cuda":
            raise RuntimeError("Full runs require a CUDA runtime. Use --smoke for fixture checks.")
        self.storage = Path(storage)
        self.local = Path(local)
        seed_all(self.cfg["seed"])
        cv2.setNumThreads(1)

    def acquire(self):
        self.rows = acquire(self.local, self.cfg)
        return len(self.rows)

    def verify(self):
        self.inventory = inspect(self.rows, self.cfg)
        if set(self.inventory.label) != {0, 1}:
            raise ValueError("Expected both labels")
        # Exclude absolute machine paths from the persistent experiment key.
        stable = self.inventory.drop(columns=["path"]).to_csv(index=False)
        code = "".join(digest(p) for p in sorted((ROOT / "src").glob("*.py")))
        token = hashlib.sha256(
            (json.dumps(self.cfg, sort_keys=True) + stable + code).encode()
        ).hexdigest()[:16]
        self.out = self.storage / (("smoke-" if self.cfg["smoke"] else "dff-") + token)
        for name in ("checkpoints", "results", "figures", "logs", "manifests", "exports"):
            (self.out / name).mkdir(parents=True, exist_ok=True)
        save_json(
            self.out / "results/provenance.json",
            dict(
                run=self.out.name,
                config=self.cfg,
                python=platform.python_version(),
                torch=str(torch.__version__),
                torchvision=str(torchvision.__version__),
                cuda=torch.version.cuda,
                hardware=torch.cuda.get_device_name() if self.device.type == "cuda" else "cpu",
                cv2=cv2.__version__,
                numpy=np.__version__,
                code_sha256=hashlib.sha256(code.encode()).hexdigest(),
            ),
        )
        libs = [
            "scipy",
            "scikit-learn",
            "Pillow",
            "matplotlib",
            "pandas",
            "PyYAML",
            "requests",
            "seaborn",
            "tqdm",
        ]
        save_json(self.out / "results/dependencies.json", {lib: md.version(lib) for lib in libs})
        if not self.cfg["smoke"]:
            save_json(
                self.out / "manifests/archives.json",
                json.loads((self.local / "images/inventory.json").read_text()),
            )
        return self.inventory.error.value_counts().to_dict()

    def explore(self):
        return explore(self.inventory, self.out, self.cfg)

    def split(self):
        self.df = split(retained(self.inventory), self.cfg)
        self.df.to_csv(self.out / "manifests/split.csv", index=False)
        return self.df.groupby(["split", "label"]).size().unstack()

    def check_loader(self):
        # Check training data only.
        x, y = next(iter(loader(self.df[self.df.split == "train"], self.cfg, True)))
        if (
            x.shape[1:] != (3, 224, 224)
            or not torch.isfinite(x).all()
            or not set(y.tolist()) <= {0.0, 1.0}
        ):
            raise ValueError("Invalid training tensors")
        return x.shape, y.shape

    def train(self, stage):
        history = fit(stage, self.df, self.cfg, self.out, self.device)
        self.cfg["batch"] = min(self.cfg["batch"], history[-1]["batch"])
        return history

    def select(self):
        results = compare(self.df, self.cfg, self.out, self.device)
        self.detector = load_detector(
            self.out / "checkpoints/detector.pt", self.device, allow_fixture=self.cfg["smoke"]
        )
        return results

    def evaluate(self):
        self.test = final_test(self.detector, self.df, self.cfg, self.out)
        return len(self.test)

    def explain(self):
        return examples(self.detector, self.test, self.out)

    def robustness(self):
        return robustness(self.detector, self.test, self.cfg, self.out)

    def errors(self):
        return error_analysis(self.test, self.out)

    def check_checkpoints(self):
        for stage in STAGES:
            state = load_pt(self.out / f"checkpoints/{stage}.last.pt")
            if not state["done"] or not state["history"] or state["run"] != self.out.name:
                raise ValueError("Incomplete training")
        detector = load_detector(
            self.out / "checkpoints/detector.pt", allow_fixture=self.cfg["smoke"]
        )
        if detector.run != self.out.name:
            raise ValueError("Wrong detector")
        return self.out / "checkpoints/detector.pt"

    def export(self):
        archive = self.out / "exports" / (self.out.name + ".zip")

        def write(tmp):
            with ZipFile(tmp, "w") as z:
                for key in ("results", "figures", "checkpoints", "logs", "manifests"):
                    for p in sorted((self.out / key).glob("*")):
                        if p.is_file() and p.suffix != ".tmp":
                            z.write(p, p.relative_to(self.out))

        atomic(archive, write)
        if not self.cfg["smoke"]:
            from .serving import package

            print("Private serving.zip SHA-256", package(self.out))
        return archive

    def finish(self, archive):
        audit(self.df, self.cfg["phash_distance"])
        expected = {
            "results/test.json",
            "results/robustness.csv",
            "results/validation.csv",
            "figures/training.png",
            "checkpoints/detector.pt",
            "figures/cam_boundary.png",
            "manifests/split.csv",
        }
        with ZipFile(archive) as z:
            if z.testzip() or not expected.issubset(z.namelist()):
                raise ValueError("Invalid export")
        print(
            "SOFTWARE FIXTURES ONLY" if self.cfg["smoke"] else "Research run",
            self.out.name,
            "verified",
        )
        return archive

    def run(self):
        self.acquire()
        self.verify()
        self.explore()
        self.split()
        self.check_loader()
        for stage in STAGES:
            self.train(stage)
        self.select()
        self.evaluate()
        self.explain()
        self.robustness()
        self.errors()
        self.check_checkpoints()
        return self.finish(self.export())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke", action="store_true", help="Run a software test on artificial patterns"
    )
    parser.add_argument("--storage", default="runs")
    parser.add_argument("--local", default="data")
    args = parser.parse_args()
    print(Experiment(args.storage, args.local, args.smoke).run())
