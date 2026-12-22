import ast

import nbformat

from src.config import ROOT


def test_portable_source():
    book = nbformat.read(ROOT / "notebooks/DeepTrace_AI_Complete.ipynb", as_version=4)
    nbformat.validate(book)
    headings = [c.source.splitlines()[0] for c in book.cells if c.cell_type == "markdown"]
    assert len(headings) == 25 and all(
        s.startswith(f"## {i:02d}.") for i, s in enumerate(headings, 1)
    )
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs
            compile(cell.source, "notebook", "exec")
    cell = next(c for c in book.cells if "FILES = " in c.source)
    files = ast.literal_eval(ast.parse(cell.source).body[1].value)
    assert files and all((ROOT / name).read_text() == text for name, text in files.items())
    assert {"src/" + p.name for p in (ROOT / "src").glob("*.py")} <= files.keys()
