import sys
from pathlib import Path

# Allow running this file directly: `python scripts/inspect_excel.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

try:
    df = pd.read_excel("data/Ewe/selected transcribed audios.xlsx")
    print("Columns:", df.columns.tolist())
    print("First few rows:")
    print(df.head())
except Exception as e:
    print(f"Error reading excel: {e}")
