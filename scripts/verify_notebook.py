"""Execute the unmodified portable notebook outside the repository in a fresh kernel."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

path = Path(__file__).resolve().parents[1] / "notebooks/DeepTrace_AI_Complete.ipynb"
work = path.parents[1] / "runs/notebook-test"
work.mkdir(exist_ok=True, parents=True)
os.environ["IPYTHONDIR"] = str(work / ".ipython")
os.environ["DEEPTRACE_SMOKE"] = "1"
os.environ["JUPYTER_RUNTIME_DIR"] = str(work)
book = nbformat.read(path, as_version=4)
nbformat.validate(book)
client = NotebookClient(
    book, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(work)}}
)
client.execute()
nbformat.write(book, work / "verified.ipynb")
print("Executed", sum(c.cell_type == "code" for c in book.cells), "cells")
print(book.cells[-1].outputs[-1]["text"])
