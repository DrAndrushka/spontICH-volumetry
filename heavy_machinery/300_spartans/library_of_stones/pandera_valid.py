import pandas as pd
import pandera.pandas as pa

from heavy_machinery.validation import YlivertainenValidation

category_validation = YlivertainenValidation.category_validation

schema = pa.DataFrameSchema(
    {
        'id': pa.Column(dtype=str, nullable=False, unique=True),
        'study_id': pa.Column(dtype=str, nullable=False, unique=True),
        'entry_year': pa.Column(dtype="Int64"),
        'age': pa.Column(
            dtype="Float64", 
            nullable=True,
            checks=[
                pa.Check.ge(18),
                pa.Check.le(120)
            ]
        ),
        'sex': pa.Column(
            dtype="category",
            nullable=True,
            checks=[*category_validation(("male", "female"))]
            ),
        

        'stage': pa.Column(
            dtype="category",
            nullable=False,
            checks=[*category_validation(("1", "2", "3"), ordered=True)]
            ),
        
        'visit_date': pa.Column(
            dtype="datetime64",
            nullable=False,
            checks=[
                pa.Check.ge(pd.Timestamp("2017-01-01")),
                pa.Check.le(pd.Timestamp.today())
            ]),
        
        'side': pa.Column(
            dtype="category",
            nullable=True,
            checks=[*category_validation(("right", "midline", "left"))]
            ),
        'location': pa.Column(
            dtype="category",
            nullable=True,
            checks=[*category_validation(("peripheral", "central"))]
            ),
        'lesion_count': pa.Column(
            dtype="Int64",
            nullable=False
            ),
        'diameter_cm': pa.Column(
            dtype="Float64",
            nullable=True,
            checks=[pa.Check.gt(0)]
            ),
        'lesion_volume': pa.Column(
            dtype="Float64",
            nullable=True,
            checks=[pa.Check.gt(0)]
            ),       
#        'episode': pa.Column(
#            dtype="category",
#            nullable=True,
#            checks=[*category_validation(("primary", "recurrent"), ordered=True)]
#            ),
        'episode': pa.Column(
            dtype="category",
            nullable=True,
            checks=[*category_validation(("primary", ), ordered=True)]
            ),
        'margin': pa.Column(
            dtype="category",
            nullable=True,
            checks=[*category_validation(("irregular", "regular"))]
            ),
        'sign_a': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_b': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_c': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        
        'halo': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'halo_volume_cm3': pa.Column(
            dtype="Float64",
            nullable=True,
            checks=[pa.Check.ge(0)]
            ),
        
        'sign_e': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_f': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_g': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_h': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_i': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_j': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_k': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        
        'sign_l': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_m': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_n': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        
        'spread': pa.Column(
            dtype="category",
            nullable=True,
            checks=[*category_validation(("no_spread", "spread", "spread_through"), ordered=False)]
            ),
        'sign_o': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'sign_p': pa.Column(
            dtype="boolean",
            nullable=True,
            ),
        'density': pa.Column(
            dtype="Float64",
            nullable=True
            ),
    
        # Derived columns — every definition in DERIVATIONS is built and validated.
        'high_stage': pa.Column(
            dtype="boolean",
            nullable=False
            ),

        'multiple_lesions': pa.Column(dtype="boolean", nullable=False),
        'spread_through': pa.Column(dtype="boolean", nullable=True),
        'male': pa.Column(dtype="boolean", nullable=True),
        'central_location': pa.Column(dtype="boolean", nullable=True),
        'midline_positioning': pa.Column(dtype="boolean", nullable=True),
        'irregular_margin': pa.Column(dtype="boolean", nullable=True),
        #'recurrent_lesion': pa.Column(dtype="boolean", nullable=True),
        'sign_h_or_i': pa.Column(dtype="boolean", nullable=True),
        'age_ge75': pa.Column(dtype="boolean", nullable=True),
        'lesion_volume_ge36': pa.Column(dtype="boolean", nullable=True),

        'halo_index': pa.Column(dtype="Float64", nullable=True),
        
        'halo_index_ge1': pa.Column(dtype="boolean", nullable=True),
        'halo_volume_ge3.64': pa.Column(dtype="boolean", nullable=True),
        'lesion_volume_ge13.95': pa.Column(dtype="boolean", nullable=True),
        'diameter_cm_gt3': pa.Column(dtype="boolean", nullable=True),
        'diameter_cm_gt6': pa.Column(dtype="boolean", nullable=True),
        'age_bins_10': pa.Column(dtype="category", nullable=True, checks=[*category_validation(("<50", "50-59", "60-69", "70-79", "80+"), ordered=True)]),
    },
    strict=True
)
