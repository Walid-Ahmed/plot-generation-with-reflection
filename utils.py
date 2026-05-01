import re
from pathlib import Path

import pandas as pd
def load_coffee_sales(path: str | Path, verbose: bool = True) -> pd.DataFrame:
    """Load coffee_sales.csv and add the derived columns the prompt assumes."""

    # --- BEFORE: raw CSV as it sits on disk ---
    df = pd.read_csv(path)

    if verbose:
        print("=" * 60)
        print("BEFORE processing (raw CSV)")
        print("=" * 60)
        print(f"Shape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nDtypes:\n{df.dtypes}")
        print(f"\nHead:\n{df.head(3)}")

    # --- Transform: match the prompt's contract ---
    df['date'] = pd.to_datetime(df['date'])  # str -> datetime64
    df['year'] = df['date'].dt.year  # new column
    df['month'] = df['date'].dt.month  # new column
    df['quarter'] = df['date'].dt.quarter  # new column

    # --- AFTER: ready for the prompt pipeline ---
    if verbose:
        print("\n" + "=" * 60)
        print("AFTER processing (matches prompt contract)")
        print("=" * 60)
        print(f"Shape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nDtypes:\n{df.dtypes}")
        print(f"\nHead:\n{df.head(3)}")
        print("=" * 60)

    return df

def run_code(code: str, df) -> None:
    # Only df is injected — the generated code must include its own imports
    namespace = {"df": df}
    exec(code, namespace)

def extract_code(response: str) -> str:
    # re.DOTALL makes '.' match newlines, required for multi-line code blocks
    match = re.search(r"<execute_python>(.*?)</execute_python>", response, re.DOTALL)
    if not match:
        raise ValueError("No <execute_python> block found in response")
    return match.group(1).strip()
