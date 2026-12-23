"""Reusable range validation helpers."""
import pandas as pd

RANGES = {
    "study_hours": (0, 24),
    "attendance": (0, 100),
    "math": (0, 100),
    "science": (0, 100),
    "english": (0, 100),
}

def validate_and_repair_ranges(df):
    cleaned = df.copy()
    for col, (low, high) in RANGES.items():
        if col not in cleaned:
            continue
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        invalid = cleaned[col].notna() & ~cleaned[col].between(low, high)
        valid = cleaned.loc[cleaned[col].between(low, high), col]
        if invalid.any():
            if valid.empty:
                raise ValueError(f"No valid values available to repair {col}")
            cleaned.loc[invalid, col] = valid.median()
    return cleaned
