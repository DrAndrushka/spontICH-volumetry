"""The 300-spartans rows the R reference script reads (invented; the CSV is git-ignored like every CSV).

    PYTHONPATH=.:heavy_machinery/300_spartans .venv/bin/python tests/reference/make_reference_data.py
"""
from heavy_machinery import REPO_ROOT

import pandas as pd

OUT = REPO_ROOT / "tests" / "fixtures" / "r_reference_data.csv"



def reference_data():
    """Spartans with a complete stage, diameter, density, sign C and age, from the fixed file."""
    d = pd.read_excel(REPO_ROOT / "heavy_machinery" / "300_spartans" / "300_spartans.xlsx").rename(columns={
    "Stage. 1 / 2 / 3": "grade", "Max diameter, cm": "diameter", "Density": "adc",
    "Sign C. 0 - no\n1 - yes": "heterogeneous", "Age, years": "age"})[["grade", "diameter", "adc", "heterogeneous", "age"]]
    for c in d:
        d[c] = d[c].apply(lambda v: v if str(v).replace(".", "", 1).isdigit() else None).astype(float)
    d = d.dropna().reset_index(drop=True)
    d.insert(0, "y", (d.pop("grade") > 1).astype(int))
    return d


if __name__ == "__main__":
    d = reference_data()
    d.to_csv(OUT, index=False)
    print(f"{len(d)} rows, {d.y.sum()} high stage -> {OUT.relative_to(REPO_ROOT)}")
