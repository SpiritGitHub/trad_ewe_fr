import pandas as pd

try:
    df = pd.read_excel("data/Ewe/selected transcribed audios.xlsx")
    print("Columns:", df.columns.tolist())
    print("First few rows:")
    print(df.head())
except Exception as e:
    print(f"Error reading excel: {e}")
