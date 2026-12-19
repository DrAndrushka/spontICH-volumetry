"""300 spartans: the fixed invented file holds every awkward case, and cleaning copes with each."""
import json

import pandas as pd
import pytest

from heavy_machinery import STUDY_ROOT
from heavy_machinery.cleaning import YlivertainenCleaning

FILE = STUDY_ROOT / "300_spartans.xlsx"
RENAME = json.loads((STUDY_ROOT / "library_of_stones" / "column_rename_map.json").read_text(encoding="utf-8"))
RAW = pd.read_excel(FILE).rename(columns=RENAME)


@pytest.fixture(scope="module")
def cleaned(tmp_path_factory):
    cleaning = YlivertainenCleaning(table=str(FILE))
    cleaning.output_root = tmp_path_factory.mktemp("spartans")  # apply_schema writes an audit file
    cleaning.df_postrename = cleaning.apply_rename()
    return cleaning.apply_schema()


def test_the_file_is_the_fixed_300_with_every_header():
    assert list(RENAME.values()) == list(RAW.columns) and len(RAW) == 300 and RAW["study_id"].is_unique


def test_every_case_is_in_the_file():
    is_number = RAW["stage"].map(lambda v: isinstance(v, (int, float)))
    cases = {
        "excel_numbers": is_number.sum() > 200 and RAW["episode"].map(lambda v: isinstance(v, (int, float))).any(),
        "stray_spaces": RAW["side"].astype(str).str.match(r"^\s|.*\s$").sum() >= 3,
        "comma_decimals": RAW["lesion_volume"].astype(str).str.contains(",").sum() >= 5,
        "mixed_dates": {type(v).__name__ for v in RAW["visit_date"].dropna()} >= {"str", "datetime"}
                       and RAW["visit_date"].astype(str).str.match(r"\d{4}-\d{2}-\d{2}$").any(),
        "missing_tokens": (RAW["density"] == "not measured").any() and (RAW["sign_l"] == "-").any()
                          and (RAW["sign_i"] == 2).any() and RAW["sign_k"].isna().any(),
        "structural_zeros": (RAW.loc[RAW["halo"] == 0, "halo_volume_cm3"].astype(str) == "0").sum() > 100,
        "rule_breaks": ((RAW["halo"] == 0) & ~RAW["halo_volume_cm3"].astype(str).isin(["0", "not measured"])).sum() == 2,
        "one_value_sign": RAW["sign_p"].isna().sum() >= 3 and (RAW["sign_p"] == 1).sum() >= 1,
        "filter_rows": (RAW["stage"] == "not staged").any() and (RAW["visit_date"] == "no visit").any()
                       and (RAW["side"] == "elsewhere").any() and (RAW["age"] < 18).any() and (RAW["episode"] == 1).any(),
    }
    from make_spartans import CASES
    assert set(cases) == set(CASES)
    assert [name for name, present in cases.items() if not present] == []


def test_cleaning_reads_every_case(cleaned):
    assert cleaned["stage"].notna().sum() == 297                       # Excel 2 meets the text level "2"; 3 not staged
    assert set(cleaned["episode"].dropna().astype(str)) == {"primary", "recurrent"}
    assert set(cleaned["side"].dropna().astype(str)) == {"right", "left", "midline", "elsewhere"}  # spaces stripped; the filter drops "elsewhere"
    assert cleaned["lesion_volume"].notna().sum() == (RAW["lesion_volume"] != "not measured").sum()  # commas read
    assert cleaned["visit_date"].notna().sum() == 297                  # every date format read; 3 "no visit"
    assert set(cleaned["sign_p"].dropna()) == {False, True}
