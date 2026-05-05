"""
Build script: assembles notebook_parts/part*.py → tutorial_frequencyquantile.ipynb

Usage:
    python notebook_parts/build_notebook.py

Each .py file uses '# %%' markers to delimit cells:
    # %%              → code cell
    # %% [markdown]   → markdown cell (lines start with '# ')

Author: Dr Merwan Roudane
"""

import json
import os
import glob
import re


def _strip_markdown_prefix(line: str) -> str:
    """Remove leading '# ' from markdown lines."""
    if line.startswith("# "):
        return line[2:]
    if line == "#":
        return ""
    return line


def build_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbformat_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    # Find and sort parts
    parts_dir = os.path.join(os.path.dirname(__file__))
    parts = sorted(glob.glob(os.path.join(parts_dir, "part*.py")))

    if not parts:
        # Try from project root
        parts = sorted(glob.glob("notebook_parts/part*.py"))

    print(f"Found {len(parts)} part files:")
    for p in parts:
        print(f"  - {os.path.basename(p)}")

    cell_count = 0
    for part in parts:
        with open(part, "r", encoding="utf-8") as f:
            content = f.read()

        # Split by cell markers
        raw_cells = re.split(r'^# %%', content, flags=re.MULTILINE)

        for raw_cell in raw_cells:
            raw_cell = raw_cell.strip()
            if not raw_cell:
                continue

            if raw_cell.startswith("[markdown]"):
                # Markdown cell
                body = raw_cell[len("[markdown]"):].strip()
                lines = body.split("\n")
                source_lines = [_strip_markdown_prefix(line) for line in lines]

                # Remove trailing empty lines
                while source_lines and source_lines[-1].strip() == "":
                    source_lines.pop()

                notebook["cells"].append({
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": [line + "\n" for line in source_lines]
                })
                cell_count += 1
            else:
                # Code cell
                lines = raw_cell.split("\n")

                # Remove trailing empty lines
                while lines and lines[-1].strip() == "":
                    lines.pop()

                notebook["cells"].append({
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {
                        "trusted": True
                    },
                    "outputs": [],
                    "source": [line + "\n" for line in lines]
                })
                cell_count += 1

    # Write the notebook
    out_path = os.path.join(os.path.dirname(parts_dir), "tutorial_frequencyquantile.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print(f"  Successfully built: {os.path.basename(out_path)}")
    print(f"  Total cells: {cell_count}")
    print(f"  Output: {out_path}")
    print(f"{'=' * 60}")
    return out_path


if __name__ == "__main__":
    build_notebook()
