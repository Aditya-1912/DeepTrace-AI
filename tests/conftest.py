from pathlib import Path

import matplotlib
import pytest
import torch

from src.config import config
from src.dataset import inspect, retained
from src.download_data import acquire
from src.splitting import split

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def face():
    return (Path(matplotlib.get_data_path()) / "sample_data/grace_hopper.jpg").read_bytes()


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    cfg = config(True)
    folder = tmp_path_factory.mktemp("inputs")
    return split(retained(inspect(acquire(folder, cfg), cfg)), cfg)
