from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("cnn", "frozen", "finetune")
LABELS = ("Authentic", "Manipulated")


def config(smoke=False):
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    cfg["smoke"] = smoke
    if smoke:
        cfg.update(pairs=15, batch=4, workers=0, epochs=dict.fromkeys(STAGES, 1))
    return cfg
