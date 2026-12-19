'''
This is a module for missingness handling
Contains the whole workflow dealing with missingness
'''

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
import pandas as pd
#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧


class YlivertainenMissingness:
    
    def __init__(self, df_premissingness):
        
        self.df_premissingness = df_premissingness

        # Data the missingness figures are drawn from (plots.plot_missingness draws them).
        self.summary_missing = None
        self.bar_data = None
        self.patterns_data = None

        self.ready_for_mice = False


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 GENERAL ANALYSIS OF MISSINGNESS
        
    #🟧🟧🟧 HELPERS    
    def _create_summary(self, df):
        n_missing = df.isna().sum().sort_values(ascending=False)
        
        n_missing_filtered = n_missing[n_missing > 0]
        pct_missing = n_missing_filtered / len(df) * 100

        table = pd.DataFrame(
            {
                "n missing": n_missing_filtered,
                "% missing": pct_missing.round(2)
            },

        ).reset_index(names="column")

        total_n = n_missing_filtered.sum()
        total_pct = total_n / (df.shape[0] * df.shape[1]) * 100
        table.loc[len(table)] = ["Total (whole dataset)", total_n, total_pct.round(2)]

        self.summary_missing = table
        return self.summary_missing
    
    def _create_bar(self):
        rows = self.summary_missing.iloc[:-1]
        missing = self.df_premissingness[rows["column"]].isna()
        alone = missing.loc[missing.sum(axis=1) == 1].sum()
        shared = missing.sum() - alone
        self.bar_data = {"rows": rows, "alone": alone, "shared": shared}
        return self.bar_data

    def _create_patterns(self, df):
        columns = self.summary_missing.iloc[:-1]["column"].tolist()
        missing = df[columns].isna()
        patterns = missing.value_counts().reset_index(name="n_patients")
        patterns["n_gaps"] = patterns[columns].sum(axis=1)
        self.patterns_data = {"patterns": patterns, "columns": columns, "counts": missing.sum().tolist()}
        return self.patterns_data

    #🟧🟧🟧 FUNCTIONALITY
    def analyze_missingness(self):
         
        df = self.df_premissingness.copy()

        if df.isna().sum().sum() > 0:
            self._create_summary(df)
            self._create_bar()
            self._create_patterns(df)
            
        else:
            print("✅ Not a single missing value in this dataset. Great stuff!") 

    def guide(self):
        import marimo as mo
        return mo.md("""
        ### 🕳️ Why are the values missing?

        **🥱 MCAR — Missing Completely At Random**  
        A radiologist, tired af, forgets to enter a value—with no link to
        patient characteristics or scan findings.

        **👴 MAR — Missing At Random**  
        A radiologist skips a lesion measurement more often in older patients; 
        age is recorded, and among patients of the same age,
        skipping is unrelated to the unrecorded lesion volume.

        **🦥 MNAR — Missing Not At Random**  
        A lazy radiologist avoids measuring especially large lesions because
        outlining them takes forever — so missingness depends on the lesion volume itself.
        (Remove those values biases towards smaller lesions)

        **🚫 STRUCTURAL — Not applicable**  
        No recurrence date because the patient never had a recurrence;
        even a motivated radiologist cannot report a date that does not exist.
        """)


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 CLASSIFY MISSINGNESS
        
    #🟧🟧🟧 HELPERS    
    def _check_missingness_cols(self, df_missing_bool: pd.DataFrame, mcar: list, mar: dict, mnar: list, structural: dict):
        
        all_missingness_cols = [col for col in df_missing_bool.columns if df_missing_bool[col].any()]
        missingness_cols_input = mcar + list(mar.keys()) + mnar + list(structural.keys())

        #🟧 keep log of incorrect values
        log_cols_dontexist = [miss_col for miss_col in missingness_cols_input if miss_col not in all_missingness_cols]
        log_cols_notinput = [miss_col for miss_col in all_missingness_cols if miss_col not in missingness_cols_input]

        dictionary_of_placement = {}
        for miss_col in mcar + list(mar.keys()) + mnar:
            dictionary_of_placement[miss_col] = dictionary_of_placement.get(miss_col, 0) + 1

        log_cols_unallowedplacement = [miss_col for miss_col,value in dictionary_of_placement.items() if value > 1]

        if log_cols_dontexist:
            string1 = "❌ These columns are absent from df or contain no missing values:\n   👉 " + "\n   👉 ".join(log_cols_dontexist)
        else:
            string1 = "✅ All cols exist"

        if log_cols_notinput:
            string2 = f"❌ These missingness cols were not listed in any of the lists:\n   👉 {"\n   👉 ".join(log_cols_notinput)}"
        else:
            string2 = "✅ All missingness cols listed"

        if log_cols_unallowedplacement:
            string3 = f"❌ Can only be in STRUCTURAL and one other missingness list. Unallowed:\n   👉 {"\n   👉 ".join(log_cols_unallowedplacement)}"
        else:
            string3 = "✅ All missingness cols in allowed placement"

        columns_passed = not (
            log_cols_dontexist
            or log_cols_notinput
            or log_cols_unallowedplacement
        )
        return string1, string2, string3, columns_passed
        
    def _check_formulae(self, df: pd.DataFrame, structural: dict):
        self._structural_masks = {}
        if not structural:
            return "✅ No structural columns to check", True

        errors = []

        for column, formula in structural.items():
            if not callable(formula):
                errors.append(f"{column}: formula is not callable")
                continue

            # Evaluate each formula once; collect common errors without stopping the loop.
            try:
                mask = formula(df)
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                errors.append(f"{column}: {type(error).__name__}: {error}")
                continue

            # Require one definite True/False value per original row, in the same order.
            if not isinstance(mask, pd.Series):
                errors.append(f"{column}: formula must return a pandas Series")
            elif not mask.index.equals(df.index):
                errors.append(f"{column}: result must match the dataframe index")
            elif not pd.api.types.is_bool_dtype(mask.dtype):
                errors.append(f"{column}: result must contain Boolean values")
            elif mask.isna().any():
                errors.append(f"{column}: result contains missing conditions")
            else:
                self._structural_masks[column] = mask.astype(bool)

        if errors:
            message = "❌ Invalid structural formulas:\n   👉 " + "\n   👉 ".join(errors)
        else:
            message = "✅ All structural formulas return valid Boolean Series"

        return message, not errors


    @staticmethod
    def _reject_mnar(mnar):
        if mnar:
            message = (
                "\n🚨🚨🚨🚨🚨🚨🚨🚨🚨🚨\n"
                "🛑🔥 MNAR DETECTED — IMPUTATION STOPPED 🔥🛑\n"
                "⚠️🧨 MNAR FUNCTIONALITY HAS TO BE ADDED 🧨⚠️\n"
                "📋🔍 AFFECTED COLUMNS: " + ", ".join(str(col).upper() for col in mnar) + "\n"
                "🚫🧬 R MICE HAS NOT BEEN STARTED 🧬🚫\n"
                "🚨🚨🚨🚨🚨🚨🚨🚨🚨🚨"
            )
            print(message, flush=True)
            raise NotImplementedError(message)

    #🟧🟧🟧 FUNCTIONALITY
    def apply_missingness_policy(
        self,
        mcar: list,
        mar: dict,
        mnar: list,
        structural: dict,
        ):
        # Reset on every attempt so a previous success cannot survive invalid inputs.
        self.ready_for_mice = False
        self.policy = None
        self._reject_mnar(mnar)
        df = self.df_premissingness.copy()
        df_missing_bool = df.isna()

        # Run both checks, even when one fails, to show all collected problems.
        string1, string2, string3, columns_passed = self._check_missingness_cols(
            df_missing_bool, mcar, mar, mnar, structural
        )
        string4, formulae_passed = self._check_formulae(df, structural)

        print("\n".join([string1, string2, string3, string4]))

        if not (columns_passed and formulae_passed):
            return

        structural_mask = pd.DataFrame(False, index=df.index, columns=df.columns)
        for column, mask in self._structural_masks.items():
            structural_mask[column] = mask & df_missing_bool[column]
        where = df_missing_bool & ~structural_mask
        unclassified = [col for col in df if where[col].any() and col not in mcar and col not in mar]
        if unclassified:
            raise ValueError(f"Nonstructural missing cells need MCAR or MAR labels: {unclassified}")

        dependencies = {}
        for column, sources in mar.items():
            if not isinstance(sources, (list, tuple)) or not sources:
                raise ValueError(f"MAR {column}: provide a nonempty list of observed driver columns")
            invalid = [source for source in sources if source not in df or source == column]
            if invalid:
                raise ValueError(f"MAR {column}: invalid driver columns: {invalid}")
            dependencies[column] = list(dict.fromkeys(sources))

        self.policy = {"mcar": list(mcar), "mar": dependencies, "mnar": [], "structural": list(structural)}
        self.structural_mask = structural_mask
        self.imputation_mask = where
        self._validated_frame = df.copy(deep=True)
        self.ready_for_mice = True  # also with nothing to fill: R then returns the data unchanged
        print("✅ Missing cells classified." if where.any().any() else "✅ No cells require imputation.")


#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
