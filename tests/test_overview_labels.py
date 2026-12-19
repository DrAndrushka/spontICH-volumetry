"""Model labels on the overview figures: AMA author names, reference numbers, predictor counts."""

from __future__ import annotations

import pytest

from heavy_machinery.design.inferential import general as pp


@pytest.mark.parametrize("citation, expected", [
    ("Alpha K, Beta V. An invented paper.", "Alpha and Beta"),
    ("Eta S, Theta Z, Iota Z. An invented paper.", "Eta et al"),
    ("Delta A, De la Kappa R, Lambda P, et al. An invented paper.",
     "Delta et al"),
    ("Kawahara Y. Solo work.", "Kawahara"),
])
def test_author_short_follows_ama(citation, expected):
    """One name, two joined by "and", three or more as "et al" — never a year.

    The paper cites by superscript reference number, so an author-year label like
    "Delta 2023" is the wrong style *and* invites a year that disagrees with
    the reference list.
    """
    assert pp._author_short(citation) == expected


def test_citation_label_carries_the_reference_number():
    published = {"x_2020": {"citation": "Gamma S, Mu GC, Nu JM, et al. T.",
                            "ReferenceNumInOurPaper": 9}}
    assert pp._citation_label("x_2020", published) == "Gamma et al$^{9}$"


def test_citation_label_without_a_number_is_still_named():
    published = {"x_2020": {"citation": "Gamma S, Mu GC, Nu JM, et al. T."}}
    assert pp._citation_label("x_2020", published) == "Gamma et al"
    assert pp._citation_label("absent", published) is None


def test_overview_labels_cite_published_models_and_count_predictors():
    assert pp._overview_label("alpha_2023", 3) == "Alpha et al$^{8}$ [3]"
    assert pp._overview_label("experimental_model_1", 9) == "Experimental model 1 [9]"
    assert pp._overview_label("top_6_variables", 6) == "Top 6 variables"
    assert pp._overview_label("top_1_variable", 1) == "Top 1 variable"

