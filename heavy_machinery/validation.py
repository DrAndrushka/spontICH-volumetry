from heavy_machinery import OUTPUT_ROOT
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import pandera.extensions as extensions


class YlivertainenValidation:
    def __init__(self):
        self.output_root = OUTPUT_ROOT
        self.output_path = Path(self.output_root) / "cleaning" / "schema_validation.json"
        self.failure_cases = pd.DataFrame()

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 VALIDATION TEMPLATE
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _template_column(name, series: pd.Series) -> str:
        dtype = "str" if series.dtype == object else repr(str(series.dtype))
        options = [f"dtype={dtype}", "nullable=True"]
        if isinstance(series.dtype, pd.CategoricalDtype):
            levels = tuple(series.cat.categories.tolist())
            options.append(f"checks=[*category_validation({levels!r}, ordered={series.cat.ordered})]")
        elif pd.api.types.is_bool_dtype(series) or pd.api.types.is_timedelta64_dtype(series):
            pass
        elif pd.api.types.is_numeric_dtype(series):
            options.append("checks=[pa.Check.ge(-np.inf), pa.Check.le(np.inf)]")
        elif pd.api.types.is_datetime64_any_dtype(series):
            options.append('checks=[pa.Check.ge(pd.Timestamp("2017-01-01")), pa.Check.le(pd.Timestamp.today())]')
        else:
            options.append("unique=True")
        return f"    {name!r}: pa.Column({', '.join(options)}),"

    #🟧🟧🟧 FUNCTIONALITY

    def pandera_template(self, df: pd.DataFrame) -> None:
        # Print editable source; preserve observed dtypes and category order.
        lines = [
            "import numpy as np",
            "import pandas as pd",
            "import pandera.pandas as pa",
            "from heavy_machinery.validation import YlivertainenValidation",
            "",
            "category_validation = YlivertainenValidation.category_validation",
            "schema = pa.DataFrameSchema({",
        ]
        lines.extend(self._template_column(name, df[name]) for name in df.columns)
        lines.append("}, strict=True)")
        print("\n".join(lines))

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 REAL DEAL VALIDATION
    #🟧🟧🟧 HELPERS

    @staticmethod
    @extensions.register_check_method(statistics=["expected", "ordered"])
    def validate_category(series: pd.Series, *, expected: tuple, ordered: bool = False) -> bool:
        # Register the check so category rules survive saving and loading.
        if not series.dropna().isin(expected).all():
            return False
        return not ordered or (
            isinstance(series.dtype, pd.CategoricalDtype)
            and series.cat.ordered
            and tuple(series.cat.categories) == tuple(expected)
        )

    @staticmethod
    def category_validation(expected: tuple, ordered: bool = False) -> tuple:
        return (pa.Check.validate_category(expected=tuple(expected), ordered=ordered),)

    def _validate(self, schema: pa.DataFrameSchema, df: pd.DataFrame) -> None:
        self.failure_cases = pd.DataFrame()
        try:
            schema(df, lazy=True)
        except pa.errors.SchemaErrors as error:
            self.failure_cases = error.failure_cases.copy()
            print(f"❌ Validation failed: {len(self.failure_cases)} failure cases.")
            raise

    #🟧🟧🟧 FUNCTIONALITY

    def pandera_validate(self, pandera_valid: pa.DataFrameSchema, df: pd.DataFrame) -> None:
        self._validate(pandera_valid, df)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        pandera_valid.to_json(self.output_path, indent=4)
        print(f"✅ Validation passed. Schema saved to {self.output_path}")

    def validate_imputed_frames(self, schema: pa.DataFrameSchema, frames: list[pd.DataFrame], *, reporter=print) -> None:
        for frame in frames:
            self._validate(schema, frame)
        reporter(f"✅ Pandera validated {len(frames)} imputed frames.")


#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
