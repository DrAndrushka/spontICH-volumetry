"""Literature models: every block in models.py carries its reference number and citation."""
from library_of_stones import models

BLOCKS = {v["id"]: v for v in models.LITERATURE_MODEL_VARIANTS}


def test_every_literature_model_carries_its_reference_number_and_citation():
    for mid, block in BLOCKS.items():
        assert isinstance(block.get("ReferenceNumInOurPaper"), int), mid
        assert str(block.get("citation", "")).strip(), mid
