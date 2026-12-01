"""Исполнить рабочие ноутбуки и обновить их HTML-представления."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT / "notebooks"
    html = ROOT / "results/html"
    html.mkdir(exist_ok=True)
    for path in sorted(directory.glob("*.ipynb")):
        book = nbformat.read(path, as_version=4)
        is_report = path.stem == "03_report"
        if is_report:
            book.cells[0].source = (ROOT / "results/REPORT.md").read_text().rstrip()
        NotebookClient(book, timeout=180, kernel_name="python3", record_timing=False,
                       resources={"metadata": {"path": str(directory)}}).execute()
        nbformat.write(book, path)
        if is_report:
            book.cells[0].source = (book.cells[0].source.replace("](../results/", "](../")
                                    .replace("](../DATA_", "](../../DATA_")
                                    .replace("](../PREREGISTRATION", "](../../PREREGISTRATION"))
        rendered, _ = HTMLExporter().from_notebook_node(book)
        (html / f"{path.stem}.html").write_text(rendered)


if __name__ == "__main__":
    main()
