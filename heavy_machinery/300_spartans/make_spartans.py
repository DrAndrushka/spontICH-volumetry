"""The recipe that wrote 300_spartans.xlsx, the fixed invented cohort the machinery is tested on.

The tests and run_spartans.py read the saved file; nothing rebuilds it. Rerun this only to change the
cohort, then commit the new file:

    .venv/bin/python heavy_machinery/300_spartans/make_spartans.py

300 made-up patients, no real patient, no real study. High-stage spartans get larger, lower-density
lesions with more signs, so the models have a modest signal to find. On top of that, CASES lists the
awkward data a real sheet brings; each sits on rows the cohort filters keep, so every stage meets it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

N, SEED = 300, 20261211
HERE = Path(__file__).parent
NOT_MEASURED = "not measured"
FILE = HERE / "300_spartans.xlsx"
CASES = {  # the awkward data each stage must cope with (tests/test_spartans.py checks every one is in the file)
    "excel_numbers": "stage and episode are Excel number cells (2, 0) where the schema has text codes ('2', '0')",
    "stray_spaces": "side codes with spaces around them (' 2', '1 ')",
    "comma_decimals": "lesion volumes written with a decimal comma ('12,5')",
    "mixed_dates": "visit dates as day-first text, ISO text and real Excel dates",
    "missing_tokens": "'not measured', '-', 2 = unclear and empty cells, each declared or MCAR",
    "structural_zeros": "halo volume 0 wherever there is no halo",
    "rule_breaks": "2 kept spartans with no halo but a halo volume above 0 (the rule reports them)",
    "one_value_sign": "sign P is 'no' in every kept row, with a few gaps (MICE must still declare both levels)",
    "filter_rows": "42 rows each cohort filter must drop (no stage, no visit, elsewhere, under 18, not primary)",
}
# (share in stage 1, share in stage 2–3) for each yes/no sign
SIGNS = {"sign_a": (.75, .75), "sign_b": (.30, .35), "sign_c": (.35, .60), "halo": (.45, .75), "sign_e": (.50, .70),
         "sign_f": (.20, .12), "sign_g": (.10, .15), "sign_h": (.05, .15), "sign_j": (.20, .12), "sign_k": (.05, .15),
         "sign_o": (.05, .08), "sign_l": (.30, .50), "sign_m": (.60, .65), "sign_n": (.50, .55)}


def make_spartans(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stage = rng.choice(["1", "2", "3"], n, p=[.70, .27, .03])
    high = stage != "1"

    def share(p_low, p_high):
        return rng.random(n) < np.where(high, p_high, p_low)

    d = {"id": np.arange(1, n + 1, dtype=float), "study_id": [f"SPA-{i:03d}" for i in range(1, n + 1)]}
    year = rng.integers(2017, 2026, n)
    d["entry_year"] = year
    d["visit_date"] = [f"{rng.integers(1, 29):02d}.{rng.integers(1, 13):02d}.{y}." for y in year]
    d["age"] = np.round(np.clip(rng.normal(60, 13, n), 19, 92), 1)
    d["sex"] = np.where(share(.22, .40), 0.0, 1.0)  # 0 = male
    d["stage"] = stage
    d["lab_available"], d["lab_marker"] = 1.0, rng.choice([0.0, 1.0], n)
    d["lab_pct"] = rng.choice(["1-2", "3-5", "5-10"], n)
    d["lab_invasion"] = d["lab_necrosis"] = d["extra_scan"] = 0.0
    d["contrast_given"] = 1.0
    d["side"] = rng.choice(["1", "2", "3"], n, p=[.42, .42, .16])
    d["location"] = np.where(share(.40, .50), 1.0, 0.0)
    d["lesion_count"] = rng.choice([1.0, 2.0, 3.0], n, p=[.90, .08, .02])
    diameter = np.clip(np.exp(rng.normal(np.log(3.3), .35, n)) * np.where(high, 1.15, 1.0), .8, 9)
    d["diameter_cm"] = np.round(diameter, 1)
    volume = np.pi / 6 * d["diameter_cm"] ** 3 * rng.uniform(.35, .9, n)  # below the sphere of its diameter
    d["lesion_volume"] = [f"{v:.1f}" for v in volume]
    d["episode"] = "0"
    d["margin"] = np.where(share(.25, .50), 2.0, 1.0)
    for sign, (low, high_share) in SIGNS.items():
        d[sign] = np.where(share(low, high_share), 1.0, 0.0)
    d["sign_i"] = np.where(share(.05, .12), 1.0, 0.0)
    halo = np.exp(rng.normal(np.log(15), 1.0, n)) * np.where(high, 2.0, 1.0)
    d["halo_volume_cm3"] = np.where(d["halo"] == 1, [f"{v:.1f}" for v in halo], "0")
    spread = np.where(high[:, None], [.60, .25, .15], [.75, .18, .07]).cumsum(1)
    d["spread"] = (rng.random(n)[:, None] > spread).sum(1).astype(float)
    density = rng.normal(.85, .11, n) - np.where(high, .10, 0)
    d["density"] = [f"{a:.2f}" for a in np.clip(density, .45, 1.4)]
    df = pd.DataFrame(d)

    # Missing cells, only in the columns declared MCAR
    def blank(col, share_missing, token, rows=None):
        rows = np.arange(n) if rows is None else rows
        df.loc[rng.choice(rows, int(round(share_missing * len(rows))), replace=False), col] = token
    blank("density", .14, NOT_MEASURED)
    blank("lesion_volume", .06, NOT_MEASURED)
    blank("halo_volume_cm3", .08, NOT_MEASURED, rows=np.flatnonzero(df["halo"] == 1))
    for col in ("sign_l", "sign_m", "sign_n"):
        df[col] = df[col].map(lambda v: str(int(v)))
        blank(col, .01, "-")
    blank("sign_i", .02, 2.0)  # 2 = unclear
    blank("sign_k", .01, np.nan)
    blank("sign_j", .01, np.nan)

    # Rows each cohort filter must drop, on distinct patients
    rows = iter(rng.permutation(n))
    dropped = []
    for col, value, k in [("stage", "not staged", 3), ("visit_date", "no visit", 3), ("side", "elsewhere", 2),
                          ("episode", "several", 1), ("episode", "1", 30)]:
        for _ in range(k):
            dropped.append(next(rows)); df.loc[dropped[-1], col] = value
    for _ in range(3):
        dropped.append(next(rows)); df.loc[dropped[-1], "age"] = float(rng.integers(12, 18))

    # CASES, on rows the filters keep
    kept = [next(rows) for _ in range(40)]
    df["sign_p"] = 0.0
    df.loc[dropped[:5], "sign_p"] = 1.0                      # one_value_sign: "yes" only in rows the filters drop
    df.loc[kept[0:3], "sign_p"] = np.nan
    df.loc[kept[3:8], "side"] = [" 2", "1 ", " 3 ", "2 ", " 1"]  # stray_spaces
    df.loc[kept[8:18], "lesion_volume"] = [f"{v:.1f}".replace(".", ",") for v in rng.uniform(5, 40, 10)]  # comma_decimals
    df.loc[kept[18:28], "visit_date"] = [f"{y}-{mo:02d}-{dd:02d}" for y, mo, dd in
                                         zip(df.loc[kept[18:28], "entry_year"], rng.integers(1, 13, 10), rng.integers(1, 29, 10))]
    df["visit_date"] = df["visit_date"].astype(object)
    for r in kept[28:38]:                                    # mixed_dates: real Excel date cells
        df.at[r, "visit_date"] = pd.Timestamp(int(df.at[r, "entry_year"]), int(rng.integers(1, 13)), int(rng.integers(1, 29)))
    df.loc[kept[38:40], ["halo", "halo_volume_cm3"]] = [0.0, "4.0"]  # rule_breaks
    # excel_numbers: number cells wherever the value is a plain code
    for col in ("stage", "episode"):
        df[col] = df[col].map(lambda v: int(v) if isinstance(v, str) and v.isdigit() else v).astype(object)

    rename = json.loads((HERE / "library_of_stones" / "column_rename_map.json").read_text(encoding="utf-8"))
    return df[list(rename.values())].set_axis(list(rename), axis=1)


if __name__ == "__main__":
    make_spartans().to_excel(FILE, index=False)
    print(f"wrote {FILE}")
