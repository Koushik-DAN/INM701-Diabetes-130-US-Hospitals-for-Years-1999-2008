from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)


#  column groups 
ID_COLS: List[str] = ["encounter_id", "patient_nbr"]
CODE_COLS: List[str] = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]
NUM_COLS: List[str] = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]
MED_COLS: List[str] = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
TARGET_COL: str = "readmitted_30"
GROUP_COL: str = "patient_nbr"

# hidden missing
HIDDEN_MISSING_LABELS = {"null", "not mapped", "not available", "unknown/invalid"}

# Constant values
CONSTANT_MED_COLS: List[str] = ["examide", "citoglipton"]
NEAR_CONSTANT_MED_COLS: List[str] = [
    "chlorpropamide",
    "acetohexamide",
    "tolbutamide",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
ACTIVE_MED_COLS: List[str] = [
    c for c in MED_COLS if c not in CONSTANT_MED_COLS and c not in NEAR_CONSTANT_MED_COLS
]

# hidden no info codes
DEFAULT_HIDDEN_NO_INFO_CODES: Dict[str, List[int]] = {
    "admission_type_id": [5, 6, 8],
    "discharge_disposition_id": [18, 25, 26],
    "admission_source_id": [9, 15, 17, 20, 21],
}

ENGINEERED_COUNT_COLS: List[str] = [
    "total_prior_visits",
    "num_active_meds",
    "num_med_changes",
    "num_med_up",
    "num_med_down",
]
ENGINEERED_RATIO_BINARY_COLS: List[str] = [
    "inpatient_ratio",
    "has_prior_inpatient",
    "a1c_measured",
]

# category orders for testing
AGE_ORDER: List[str] = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]
A1C_ORDER: List[str] = ["Not_Tested", "Norm", ">7", ">8"]
GLU_ORDER: List[str] = ["Not_Tested", "Norm", ">200", ">300"]
MED_ORDER: List[str] = ["No", "Down", "Steady", "Up"]

DEFAULT_POOL_COLS: Tuple[str, ...] = (
    "medical_specialty",
    "payer_code",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "diag_1",
    "diag_2",
    "diag_3",
)


# data csv location
def find_repo_root(start: Path | None = None) -> Path:
   
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "data" / "diabetic_data.csv").exists():
            return candidate
        if (candidate / "coursework" / "data" / "diabetic_data.csv").exists():
            return candidate / "coursework"
    raise FileNotFoundError(
        "no data/diabetic_data.csv in "
        f"{origin}."
    )

# id mapping location
def load_id_mapping(data_dir: Path | str) -> Dict[str, Dict[int, str]]:
    data_path = Path(data_dir)
    map_path = next(
        (p for p in data_path.iterdir() if p.name.lower() == "ids_mapping.csv"),
        None,
    )
    if map_path is None:
        raise FileNotFoundError(f"mapping csv not found in {data_path}")

    tables: Dict[str, Dict[int, str]] = {}
    current: Dict[int, str] | None = None
    with open(map_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row or not row[0].strip():
                continue
            key = row[0].strip()
            if key.endswith("_id"):
                current = tables.setdefault(key, {})
            else:
                if current is None:
                    raise ValueError(f"row before header: {row}")
                current[int(key)] = ",".join(row[1:]).strip()
    return tables

# load raw data
def load_raw_data(data_dir: Path | str | None = None) -> Tuple[pd.DataFrame, Dict[str, Dict[int, str]]]:
    
    data_path = Path(data_dir) if data_dir is not None else find_repo_root() / "data"
    csv_path = data_path / "diabetic_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"no dataset at {csv_path}")

    df = pd.read_csv(
        csv_path,
        na_values=["?"],
        keep_default_na=False,
        low_memory=False,
    )
    id_map = load_id_mapping(data_path)

    # data  checks 
    assert df.shape == (101766, 50), f"err dataset shape: {df.shape}"
    assert df["encounter_id"].is_unique, "encounter_id identify each row"
    assert (df["A1Cresult"] == "None").any(), "no A1Cresult NaN"
    assert (df["max_glu_serum"] == "None").any(), "no max_glu_serum NaN "
    assert set(df["readmitted"]) == {"<30", ">30", "NO"}, "unexpected readmitted labels"

    for col in CODE_COLS:
        unmapped = set(df[col].unique()) - set(id_map[col])
        assert not unmapped, f"unmapped codes in {col}: {unmapped}"

    return df, id_map


# exclude discharge codes
def get_excluded_discharge_codes(id_map: Dict[str, Dict[int, str]]) -> List[int]:
    disp_table = id_map["discharge_disposition_id"]
    codes = sorted(
        code
        for code, desc in disp_table.items()
        if ("expired" in desc.lower()) or ("hospice" in desc.lower())
    )
    if not codes:
        raise ValueError("no expired or hospice codes  .")
    return codes




def filter_cohort(
    df: pd.DataFrame,
    id_map: Dict[str, Dict[int, str]],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    
    exclude_codes = get_excluded_discharge_codes(id_map)
    is_excluded = df["discharge_disposition_id"].isin(exclude_codes)

    cohort = df.loc[~is_excluded].copy()

    # standardise invalid gender labels 
    invalid_gender_mask = ~cohort["gender"].isin(["Female", "Male"])
    n_invalid_gender = int(invalid_gender_mask.sum())
    cohort.loc[invalid_gender_mask, "gender"] = "Unknown"

    cohort[TARGET_COL] = (cohort["readmitted"] == "<30").astype(int)
    cohort = cohort.reset_index(drop=True)

    summary: Dict[str, object] = {
        "raw_rows": int(len(df)),
        "raw_unique_patients": int(df[GROUP_COL].nunique()),
        "excluded_discharge_codes": exclude_codes,
        "excluded_rows": int(is_excluded.sum()),
        "cohort_rows": int(len(cohort)),
        "cohort_unique_patients": int(cohort[GROUP_COL].nunique()),
        "invalid_gender_mapped": n_invalid_gender,
        "positive_count": int(cohort[TARGET_COL].sum()),
        "positive_rate": float(cohort[TARGET_COL].mean()),
    }
    return cohort, summary


def create_or_load_split(
    cohort: pd.DataFrame,
    split_path: Path | str | None = None,
    random_state: int = 42,
    n_splits: int = 5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    path = (
        Path(split_path)
        if split_path is not None
        else find_repo_root() / "results" / "split_indices.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        dev_idx = np.asarray(payload["dev_indices"], dtype=int)
        test_idx = np.asarray(payload["test_indices"], dtype=int)
        meta = payload["metadata"]
        assert meta["cohort_rows"] == len(cohort), (
            f"Saved split expects {meta['cohort_rows']} rows, got {len(cohort)}"
        )
    else:
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        dev_idx, test_idx = next(
            sgkf.split(cohort, cohort[TARGET_COL], groups=cohort[GROUP_COL])
        )
        dev_idx = np.sort(dev_idx)
        test_idx = np.sort(test_idx)

        dev_patients = set(cohort.iloc[dev_idx][GROUP_COL].unique())
        test_patients = set(cohort.iloc[test_idx][GROUP_COL].unique())
        assert dev_patients.isdisjoint(test_patients), (
            "has leakage"
        )

        meta = {
            "method": f"StratifiedGroupKFold(n_splits={n_splits}, fold=0 as test)",
            "random_state": int(random_state),
            "cohort_rows": int(len(cohort)),
            "dev_rows": int(len(dev_idx)),
            "test_rows": int(len(test_idx)),
            "dev_fraction": float(len(dev_idx) / len(cohort)),
            "test_fraction": float(len(test_idx) / len(cohort)),
            "dev_unique_patients": int(len(dev_patients)),
            "test_unique_patients": int(len(test_patients)),
            "dev_positive_rate": float(cohort.iloc[dev_idx][TARGET_COL].mean()),
            "test_positive_rate": float(cohort.iloc[test_idx][TARGET_COL].mean()),
        }
        payload = {
            "metadata": meta,
            "dev_indices": dev_idx.tolist(),
            "test_indices": test_idx.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    #  reverify 0 overlap 
    assert len(dev_idx) + len(test_idx) == len(cohort), "split not cover all rows"
    assert len(np.intersect1d(dev_idx, test_idx)) == 0, "Overlapping row"
    dev_patients = set(cohort.iloc[dev_idx][GROUP_COL].unique())
    test_patients = set(cohort.iloc[test_idx][GROUP_COL].unique())
    assert dev_patients.isdisjoint(test_patients), (
        "leakage detect"
    )

    return dev_idx, test_idx, meta


def load_dev_test_data(
    data_dir: Path | str | None = None,
    split_path: Path | str | None = None,
    random_state: int = 42,
) -> Dict[str, object]:
    
    raw_df, id_map = load_raw_data(data_dir=data_dir)
    cohort, cohort_summary = filter_cohort(raw_df, id_map)
    dev_idx, test_idx, split_meta = create_or_load_split(
        cohort, split_path=split_path, random_state=random_state
    )

    feature_cols = [c for c in cohort.columns if c not in ("readmitted", TARGET_COL)]
    dev_df = cohort.iloc[dev_idx].reset_index(drop=True)
    test_df = cohort.iloc[test_idx].reset_index(drop=True)

    return {
        "X_dev": dev_df[feature_cols].copy(),
        "y_dev": dev_df[TARGET_COL].to_numpy(dtype=int),
        "groups_dev": dev_df[GROUP_COL].to_numpy(),
        "X_test": test_df[feature_cols].copy(),
        "y_test": test_df[TARGET_COL].to_numpy(dtype=int),
        "groups_test": test_df[GROUP_COL].to_numpy(),
        "id_map": id_map,
        "cohort_summary": cohort_summary,
        "split_meta": split_meta,
    }


def get_hidden_no_info_codes(id_map: Dict[str, Dict[int, str]]) -> Dict[str, List[int]]:
    return {
        col: sorted(
            code
            for code, desc in id_map[col].items()
            if desc.strip().lower() in HIDDEN_MISSING_LABELS
        )
        for col in CODE_COLS
    }

def map_icd9_code(code: object) -> str:
    if pd.isna(code):
        return "Unknown"
    s = str(code).strip()
    if not s or s == "?":
        return "Unknown"
    if s.startswith(("V", "E", "v", "e")):
        return "Other"
    if s.startswith("250"):
        return "Diabetes"
    try:
        val = float(s)
    except ValueError:
        return "Other"

    if (390 <= val <= 459) or val == 785:
        return "Circulatory"
    if (460 <= val <= 519) or val == 786:
        return "Respiratory"
    if (520 <= val <= 579) or val == 787:
        return "Digestive"
    if 800 <= val <= 999:
        return "Injury"
    if 710 <= val <= 739:
        return "Musculoskeletal"
    if (580 <= val <= 629) or val == 788:
        return "Genitourinary"
    if 140 <= val <= 239:
        return "Neoplasms"
    return "Other"




class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        hidden_codes: Dict[str, List[int]] | None = None,
        use_icd9_grouping: bool = True,
        use_engineered_aggregates: bool = True,
        drop_high_missing_nominals: bool = False,
        drop_near_constant_meds: bool = True,
    ) -> None:
        self.hidden_codes = hidden_codes
        self.use_icd9_grouping = use_icd9_grouping
        self.use_engineered_aggregates = use_engineered_aggregates
        self.drop_high_missing_nominals = drop_high_missing_nominals
        self.drop_near_constant_meds = drop_near_constant_meds

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "ClinicalFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        hidden_lookup = (
            self.hidden_codes
            if self.hidden_codes is not None
            else DEFAULT_HIDDEN_NO_INFO_CODES
        )

        if self.use_engineered_aggregates:
            df["total_prior_visits"] = (
                df["number_outpatient"]
                + df["number_emergency"]
                + df["number_inpatient"]
            )
            df["inpatient_ratio"] = df["number_inpatient"] / (
                df["total_prior_visits"] + 1.0
            )
            df["has_prior_inpatient"] = (df["number_inpatient"] > 0).astype(int)

            present_meds = [c for c in MED_COLS if c in df.columns]
            med_block = df[present_meds]
            df["num_active_meds"] = (med_block != "No").sum(axis=1).astype(int)
            df["num_med_changes"] = med_block.isin(["Up", "Down"]).sum(axis=1).astype(int)
            df["num_med_up"] = (med_block == "Up").sum(axis=1).astype(int)
            df["num_med_down"] = (med_block == "Down").sum(axis=1).astype(int)
            df["a1c_measured"] = (
                ~df["A1Cresult"].isin(["None", "Not_Tested"]) & df["A1Cresult"].notna()
            ).astype(int)

    #    clinical grouping
        for diag_col in ("diag_1", "diag_2", "diag_3"):
            if diag_col in df.columns:
                if self.use_icd9_grouping:
                    df[diag_col] = df[diag_col].map(map_icd9_code)
                else:
                    df[diag_col] = df[diag_col].fillna("Unknown").astype(str)

        # unknown category
        for col in CODE_COLS:
            if col in df.columns:
                bad_codes = set(hidden_lookup.get(col, []))
                df[col] = df[col].map(
                    lambda v: "Unknown"
                    if (pd.isna(v) or (isinstance(v, (int, np.integer)) and int(v) in bad_codes))
                    else str(int(v)) if isinstance(v, (int, np.integer)) else str(v)
                )

        # untested category labels
        for nom_col in ("race", "gender", "payer_code", "medical_specialty"):
            if nom_col in df.columns:
                df[nom_col] = df[nom_col].fillna("Unknown").astype(str)

        for lab_col in ("A1Cresult", "max_glu_serum"):
            if lab_col in df.columns:
                df[lab_col] = (
                    df[lab_col]
                    .fillna("Not_Tested")
                    .replace({"None": "Not_Tested"})
                    .astype(str)
                )

        # drop missing things
        drop_cols = list(ID_COLS) + ["weight"] + list(CONSTANT_MED_COLS)
        if self.drop_near_constant_meds:
            drop_cols.extend(NEAR_CONSTANT_MED_COLS)
        if self.drop_high_missing_nominals:
            drop_cols.extend(["payer_code", "medical_specialty"])

        existing_drops = [c for c in drop_cols if c in df.columns]
        df = df.drop(columns=existing_drops)

        return df


def _safe_log1p(X: np.ndarray) -> np.ndarray:

    return np.log1p(np.clip(np.asarray(X, dtype=float), 0.0, None))



class RareCategoryPooler(BaseEstimator, TransformerMixin):
    
    def __init__(
        self,
        cols: Tuple[str, ...] = DEFAULT_POOL_COLS,
        min_freq: float = 0.01,
        other_label: str = "Other",
        preserve_labels: Tuple[str, ...] = ("Unknown", "Not_Tested"),
    ) -> None:
        self.cols = cols
        self.min_freq = min_freq
        self.other_label = other_label
        self.preserve_labels = preserve_labels

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "RareCategoryPooler":
        self.frequent_levels_: Dict[str, set] = {}
        preserve = set(self.preserve_labels)
        for col in self.cols:
            if col in X.columns:
                freqs = X[col].astype(str).value_counts(normalize=True)
                keep = set(freqs[freqs >= self.min_freq].index)
                self.frequent_levels_[col] = keep | preserve
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col, keep in self.frequent_levels_.items():
            if col in df.columns:
                s = df[col].astype(str)
                df[col] = s.where(s.isin(keep), self.other_label)
        return df

def build_preprocessor(
    hidden_codes: Dict[str, List[int]] | None = None,
    scale_numeric: bool = True,
    log_counts: bool = True,
    use_icd9_grouping: bool = True,
    use_engineered_aggregates: bool = True,
    drop_high_missing_nominals: bool = False,
    drop_near_constant_meds: bool = True,
    ordinal_mode: bool = False,
    rare_min_freq: float = 0.01,
) -> Pipeline:
   
    count_cols = list(NUM_COLS) + (
        list(ENGINEERED_COUNT_COLS) if use_engineered_aggregates else []
    )
    ratio_cols = list(ENGINEERED_RATIO_BINARY_COLS) if use_engineered_aggregates else []

    med_cols = list(ACTIVE_MED_COLS) if drop_near_constant_meds else [
        c for c in MED_COLS if c not in CONSTANT_MED_COLS
    ]
    nominal_cols = [
        "race",
        "gender",
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id",
        "diag_1",
        "diag_2",
        "diag_3",
        "change",
        "diabetesMed",
    ]
    if not drop_high_missing_nominals:
        nominal_cols.extend(["payer_code", "medical_specialty"])

    #  count pipeline
    count_steps: List[Tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median"))
    ]
    if log_counts:
        count_steps.append(
            ("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one"))
        )
    if scale_numeric:
        count_steps.append(("scale", StandardScaler()))
    count_pipe = Pipeline(count_steps)

    transformers: List[Tuple[str, object, List[str]]] = [
        ("counts", count_pipe, count_cols),
    ]

    if ratio_cols:
        ratio_steps: List[Tuple[str, object]] = [
            ("impute", SimpleImputer(strategy="median"))
        ]
        if scale_numeric:
            ratio_steps.append(("scale", StandardScaler()))
        transformers.append(("ratios", Pipeline(ratio_steps), ratio_cols))

    if ordinal_mode:
        ord_cols = ["age", "A1Cresult", "max_glu_serum"] + med_cols
        ord_categories = [AGE_ORDER, A1C_ORDER, GLU_ORDER] + [MED_ORDER] * len(med_cols)
        ord_steps: List[Tuple[str, object]] = [
            (
                "ord",
                OrdinalEncoder(
                    categories=ord_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            )
        ]
        if scale_numeric:
            ord_steps.append(("scale", StandardScaler()))
        transformers.append(("ord_feats", Pipeline(ord_steps), ord_cols))
        ohe_cols = nominal_cols
    else:
        ohe_cols = nominal_cols + ["age", "A1Cresult", "max_glu_serum"] + med_cols

    ohe_pipe = Pipeline(
        [
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop="if_binary",
                    dtype=np.float32,
                ),
            )
        ]
    )
    transformers.append(("cat", ohe_pipe, ohe_cols))

    col_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        [
            (
                "clinical_fe",
                ClinicalFeatureEngineer(
                    hidden_codes=hidden_codes,
                    use_icd9_grouping=use_icd9_grouping,
                    use_engineered_aggregates=use_engineered_aggregates,
                    drop_high_missing_nominals=drop_high_missing_nominals,
                    drop_near_constant_meds=drop_near_constant_meds,
                ),
            ),
            ("rare_pooler", RareCategoryPooler(min_freq=rare_min_freq)),
            ("encoder", col_transformer),
        ]
    )
