import json

nb = json.load(open("tutorial_frequencyquantile.ipynb", "r", encoding="utf-8"))
md = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
total = len(nb["cells"])

print(f"Markdown cells: {len(md)}")
print(f"Code cells:     {len(code)}")
print(f"Total cells:    {total}")
print()

for i, c in enumerate(nb["cells"]):
    first_line = c["source"][0].strip()[:90] if c["source"] else "(empty)"
    tag = "MD  " if c["cell_type"] == "markdown" else "CODE"
    print(f"  [{tag}] Cell {i+1:2d}: {first_line}")
