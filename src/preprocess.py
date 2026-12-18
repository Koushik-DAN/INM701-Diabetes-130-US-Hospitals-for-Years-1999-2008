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

