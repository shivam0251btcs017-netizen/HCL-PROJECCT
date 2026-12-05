import re
import numpy as np
import pandas as pd

CLASS_TARGET = "deal_won"
REG_TARGET = "final_deal_revenue"
ID_COLUMNS = ["deal_id", "sales_rep_id"]

POST_OUTCOME_COLUMNS = ["customer_satisfaction_score", "sales_cycle_days"]

def parse_money(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().replace(",", "")
    # Support currency signs and K/M suffixes, without treating arbitrary text as zero.
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*([kKmM]?)", s)
    if not match:
        return np.nan
    number = float(match.group(1))
    suffix = match.group(2).lower()
    return number * (1000 if suffix == "k" else 1000000 if suffix == "m" else 1)

def normalize_target(series):
    mapping = {
        "won": 1, "win": 1, "yes": 1, "1": 1, "true": 1,
        "lost": 0, "loss": 0, "no": 0, "0": 0, "false": 0
    }
    return series.astype(str).str.strip().str.lower().map(mapping)

def clean_dataset(raw: pd.DataFrame):
    df = raw.copy()
    df.columns = (df.columns.astype(str).str.strip().str.lower()
                  .str.replace(r"\s+", "_", regex=True))
    audit = {
        "original_rows": int(len(df)),
        "original_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": df.isna().sum().to_dict(),
    }
    df = df.drop_duplicates().reset_index(drop=True)

    if "deal_amount_quoted" in df:
        df["deal_amount_quoted"] = df["deal_amount_quoted"].map(parse_money)

    for col in df.select_dtypes(include="object").columns:
        if col not in ["date_of_deal_creation", CLASS_TARGET]:
            df[col] = df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)

    # Keep categorical columns compatible with scikit-learn across pandas versions.
    for col in df.select_dtypes(include=["string", "object"]).columns:
        if col != CLASS_TARGET:
            df[col] = df[col].astype("object").where(df[col].notna(), np.nan)

    # Explicit known typo fixes from the project brief.
    if "lead_source" in df:
        df["lead_source"] = df["lead_source"].replace({
            "Referal": "Referral", "referal": "Referral",
            "Outboud": "Outbound", "outboud": "Outbound"
        })
    if "industry" in df:
        df["industry"] = df["industry"].str.title()
    if "competitor_involved" in df:
        df["competitor_involved"] = df["competitor_involved"].str.title()

    if "date_of_deal_creation" in df:
        # Mixed date formats: coerce unparseable values to missing; date-derived features are safe.
        parsed = pd.to_datetime(df["date_of_deal_creation"], errors="coerce", format="mixed", dayfirst=True)
        df["deal_creation_year"] = parsed.dt.year
        df["deal_creation_month"] = parsed.dt.month
        df["deal_creation_dayofweek"] = parsed.dt.dayofweek
        df = df.drop(columns=["date_of_deal_creation"])

    for col in ["sales_cycle_days", "deal_amount_quoted"]:
        if col in df:
            df.loc[pd.to_numeric(df[col], errors="coerce") < 0, col] = np.nan

    if "deal_won" in df:
        df["deal_won"] = normalize_target(df["deal_won"])

    df = engineer_features(df)

    audit["cleaned_rows"] = int(len(df))
    audit["cleaned_missing_by_column"] = df.isna().sum().to_dict()
    return df, audit

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "deal_amount_quoted" in df:
        df["deal_amount_quoted_log"] = np.log1p(df["deal_amount_quoted"].clip(lower=0))
        df["deal_size_category"] = pd.cut(
            df["deal_amount_quoted"],
            bins=[-np.inf, 25_000, 100_000, 500_000, np.inf],
            labels=["Small", "Medium", "Large", "Enterprise"],
        )

    if "discount_offered_percent" in df:
        df["discount_category"] = pd.cut(
            df["discount_offered_percent"], bins=[-np.inf, 5, 15, np.inf],
            labels=["Low", "Medium", "High"],
        )

    if "rep_experience_years" in df:
        df["rep_experience_category"] = pd.cut(
            df["rep_experience_years"], bins=[-np.inf, 2, 5, 10, np.inf],
            labels=["New", "Developing", "Experienced", "Senior"],
        )

    if "account_tenure_years" in df:
        df["account_tenure_category"] = pd.cut(
            df["account_tenure_years"], bins=[-np.inf, 1, 3, 7, np.inf],
            labels=["New", "Growing", "Established", "Long-term"],
        )

    if "num_touchpoints" in df and "num_meetings" in df:
        meetings = df["num_meetings"].replace(0, np.nan)
        df["meeting_to_touchpoint_ratio"] = df["num_touchpoints"] / meetings

    if "num_meetings" in df and "num_emails_exchanged" in df:
        meetings = df["num_meetings"].replace(0, np.nan)
        df["email_to_meeting_ratio"] = df["num_emails_exchanged"] / meetings

    if "decision_maker_engagement_score" in df:
        df["engagement_level"] = pd.cut(
            df["decision_maker_engagement_score"], bins=[-np.inf, 4, 7, np.inf],
            labels=["Low", "Medium", "High"],
        )

    return df

def make_feature_frame(df: pd.DataFrame, target: str, exclude_post_outcome: bool = True):
    excluded = set(ID_COLUMNS + [CLASS_TARGET, REG_TARGET])
    if exclude_post_outcome:
        excluded.update(POST_OUTCOME_COLUMNS)

    X = df.drop(columns=[c for c in excluded if c in df.columns], errors="ignore").copy()
    y = df[target].copy() if target in df.columns else pd.Series(1, index=df.index)

    valid = y.notna()
    X, y = X.loc[valid].copy(), y.loc[valid].copy()

    for col in X.columns:
        if pd.api.types.is_object_dtype(X[col]) or isinstance(X[col].dtype, pd.StringDtype):
            X[col] = X[col].astype("object").where(X[col].notna(), np.nan)

    return X, y
