"""
Datasets used in the paper. Each loader returns the list of group matrices, before standardization.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

TWO_GROUPS = ["heart", "german", "credit", "student", "adult", "compas", "communities", "recidivism"]
MULTIPLE_GROUPS = ["compas", "communities"]
SYNTHETIC = ["random3", "random4", "random5", "random6"]


def load_two_groups(name):
    """Load a dataset with two groups. Groups are defined by sex, except for communities (racial majority)."""
    loaders = {
        "heart": _heart,
        "german": _german,
        "credit": _credit,
        "student": _student,
        "adult": _adult,
        "compas": _compas_two_groups,
        "communities": _communities_two_groups,
        "recidivism": _recidivism,
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset: {name}. Available datasets: {', '.join(loaders)}")
    return loaders[name]()


def load_multiple_groups(name):
    """
    Load a dataset with more than two groups: compas (three age groups), communities (four ethnic groups), or
    random3, ..., random6 (three to six groups of 50 x 10 matrices with standard Gaussian entries).
    """
    if name == "compas":
        return _compas_three_groups()
    if name == "communities":
        return _communities_four_groups()
    if name in SYNTHETIC:
        return [generate_matrix(50, 10) for _ in range(int(name[-1]))]
    raise ValueError(f"Unknown dataset: {name}. Available datasets: {', '.join(MULTIPLE_GROUPS + SYNTHETIC)}")


def generate_matrix(m, n):
    """Generate an m x n matrix with i.i.d. standard Gaussian entries."""
    return np.random.randn(m, n)


def standardize(groups):
    """Standardize the columns of each group."""
    return [StandardScaler().fit_transform(np.asarray(A).astype(float)) for A in groups]


# Helpers


def _split(df, column, labels):
    """Group matrices for the given labels of a column, which is removed."""
    return [df[df[column] == label].drop(columns=column).to_numpy().astype(float) for label in labels]


def _encode(df, column):
    df[column] = LabelEncoder().fit_transform(df[column])
    return pd.get_dummies(df)


def _drop_missing(df):
    return df.replace("?", np.nan).dropna().reset_index(drop=True)


def _to_days(df, columns, base_date, **kwargs):
    """Replace dates with the number of days since the base date."""
    for column in columns:
        df[column] = (pd.to_datetime(df[column], errors="coerce", **kwargs) - base_date).dt.days
    return df


# Two groups


def _heart():
    df = pd.read_csv(DATA_DIR / "heart-disease" / "cleveland.data")
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    df["sex"] = LabelEncoder().fit_transform(df["sex"])
    return _split(df, "sex", [1, 0])


def _adult():
    df = pd.read_csv(DATA_DIR / "adult" / "adult.data")
    return _split(_encode(df, "sex"), "sex", [1, 0])


def _german():
    df = pd.read_csv(DATA_DIR / "german-credit" / "german.data", delimiter=" ", header=None)
    df.columns = ["checkingAcc", "durMonth", "creditHist", "purpose", "creditAmt", "savingsAcc", "employmentSince",
                  "instalRate", "personalStatus", "otherDebtors", "recidenceSize", "property", "age", "instalPlans",
                  "housing", "numOfCreditCards", "job", "dependents", "telephone", "foreignWorker", "decision"]
    df["sex"] = np.where(df["personalStatus"].isin(["A92", "A95"]), "female", "male")
    return _split(_encode(df, "sex"), "sex", [1, 0])


def _credit():
    df = pd.read_csv(DATA_DIR / "credit-card" / "credit-card.csv").rename(columns={"SEX": "sex"})
    return _split(_encode(df, "sex"), "sex", [1, 0])


def _student():
    df = pd.read_csv(DATA_DIR / "student" / "student-por.csv", delimiter=";")
    return _split(_encode(df, "sex"), "sex", [1, 0])


def _compas():
    df = pd.read_csv(DATA_DIR / "compas" / "compas-scores.csv", low_memory=False)
    dates = ["compas_screening_date", "dob", "c_jail_in", "c_jail_out", "c_offense_date", "vr_offense_date",
             "v_screening_date", "screening_date"]
    df = _to_days(df, dates, pd.to_datetime("1900-01-01"))
    columns = dates + ["sex", "age", "age_cat", "race", "juv_fel_count", "decile_score", "juv_misd_count",
                       "juv_other_count", "priors_count", "days_b_screening_arrest", "c_days_from_compas",
                       "c_charge_degree", "c_charge_desc", "is_recid", "r_charge_degree", "is_violent_recid",
                       "v_type_of_assessment", "v_decile_score", "v_score_text", "type_of_assessment",
                       "decile_score.1", "score_text"]
    return _drop_missing(df[columns])


def _compas_two_groups():
    return _split(_encode(_compas(), "sex"), "sex", [1, 0])


def _communities():
    df = pd.read_csv(DATA_DIR / "communities" / "communities.data", low_memory=False)
    df = df.drop(columns=["county", "community", "communityname", "LemasSwornFT", "LemasSwFTPerPop",
                          "LemasSwFTFieldOps", "LemasSwFTFieldPerPop", "LemasTotalReq", "LemasTotReqPerPop",
                          "PolicReqPerOffic", "PolicPerPop", "RacialMatchCommPol", "PctPolicWhite", "PctPolicBlack",
                          "PctPolicHisp", "PctPolicAsian", "PctPolicMinor", "OfficAssgnDrugUnits",
                          "NumKindsDrugsSeiz", "PolicAveOTWorked", "PolicCars", "PolicOperBudg",
                          "LemasPctPolicOnPatr", "LemasGangUnitDeploy", "PolicBudgPerPop"])
    return df.replace("?", 0).copy()


def _communities_two_groups():
    df = _communities()
    df["majorityWhite"] = (df["racePctWhite"] >= 0.5).astype(int)
    return _split(df.drop(columns=["racePctWhite", "racepctblack"]), "majorityWhite", [1, 0])


def _recidivism():
    df = pd.read_csv(DATA_DIR / "recividism-juvenile" / "recividism-juvenile.csv", low_memory=False)
    dates = ["V10_data_naixement", "V22_data_fet", "V30_data_inici_programa", "V31_data_fi_programa"]
    df = _to_days(df, dates, pd.to_datetime("1970-01-01"), format="%Y-%m-%d %H:%M:%S")
    columns = ["V1_sexe", "V2_estranger", "V3_nacionalitat", "V5_edat_fet_agrupat", "V6_provincia", "V7_comarca",
               "V8_edat_fet", "V9_edat_final_programa", "V10_data_naixement", "V11_antecedents",
               "V12_nombre_ante_agrupat", "V13_nombre_fets_agrupat", "V14_fet", "V15_fet_agrupat",
               "V16_fet_violencia", "V17_fet_tipus", "V19_fets_desagrupats", "V20_nombre_antecedents",
               "V21_fet_nombre", "V22_data_fet", "V23_territori", "V24_programa", "V25_programa_mesura",
               "V27_durada_programa_agrupat", "V28_temps_inici", "V29_durada_programa", "V30_data_inici_programa",
               "V31_data_fi_programa"]
    return _split(_encode(_drop_missing(df[columns]), "V1_sexe"), "V1_sexe", [1, 0])


# More than two groups


def _compas_three_groups():
    df = _compas()
    df["age_group"] = pd.qcut(df["age"], 3, labels=["Q1", "Q2", "Q3"])
    return _split(_encode(df, "age_group"), "age_group", [0, 1, 2])


def _communities_four_groups():
    df = _communities()
    races = ["racePctAsian", "racePctWhite", "racepctblack", "racePctHisp"]
    df["group"] = df[races].idxmax(axis=1)
    df = df.dropna()
    return [A.astype(np.float32).astype(float) for A in _split(df, "group", races)]
