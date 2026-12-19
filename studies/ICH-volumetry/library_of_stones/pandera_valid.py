import pandas as pd
import pandera.pandas as pa

from heavy_machinery.validation import YlivertainenValidation

category_validation = YlivertainenValidation.category_validation

GCS_LEVELS = tuple(range(3, 16))
ICH_SCORE_LEVELS = tuple(range(0, 7))

schema = pa.DataFrameSchema(
    {
        'no': pa.Column(dtype=str, nullable=False, unique=True),
        'patient_id': pa.Column(dtype=str, nullable=False),   # hidden (keep=False); patients 54 and 57 share one
        'year': pa.Column(
            dtype="Int64",
            nullable=False,
            checks=[pa.Check.ge(2000), pa.Check.le(pd.Timestamp.today().year)]
            ),
        'male': pa.Column(dtype="boolean", nullable=False),
        'age': pa.Column(
            dtype="Float64",
            nullable=False,
            checks=[pa.Check.ge(18), pa.Check.le(120)]
            ),

        # Hematoma: ABC/2 diameters (cm) and both volumes (cm3)
        'AP_cm': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0), pa.Check.le(20)]),
        'LL_cm': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0), pa.Check.le(20)]),
        'CC_cm': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0), pa.Check.le(20)]),
        'volume_abc2_cm3': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0)]),
        'volume_semiauto_cm3': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0)]),
        # Reader 2 (experienced radiologist): inter-reader agreement only
        'volume_abc2_r2_cm3': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0)]),
        'volume_semiauto_r2_cm3': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0)]),
        'IVH': pa.Column(dtype="boolean", nullable=False),
        'infratentorial_location_ICH': pa.Column(dtype="boolean", nullable=False),

        # Laboratory and clinical scores
        'd_dimer_admission': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.ge(0)]),
        'GCS_admission': pa.Column(dtype="Int64", nullable=False, checks=[pa.Check.isin(GCS_LEVELS)]),
        'ICH_score_admission': pa.Column(dtype="Int64", nullable=False, checks=[pa.Check.isin(ICH_SCORE_LEVELS)]),
        # Missing = died (structural); otherwise a real GCS 3–15
        'GCS_discharge': pa.Column(
            dtype="Int64",
            nullable=True,
            checks=[pa.Check.isin(GCS_LEVELS)]
            ),

        # Derived columns — every definition in DERIVATIONS is built and validated.
        'died': pa.Column(dtype="boolean", nullable=False),
        'severe_GCS': pa.Column(dtype="boolean", nullable=False),
        'GCS_group_admission': pa.Column(
            dtype="category",
            nullable=False,
            checks=[*category_validation(("mild", "moderate", "severe"), ordered=True)]
            ),
        'volume_abc2_log': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0)]),
        'volume_semiauto_log': pa.Column(dtype="Float64", nullable=False, checks=[pa.Check.gt(0)]),
    },
    strict=True
)
