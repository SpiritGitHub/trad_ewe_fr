import pandas as pd

try:
    df = pd.read_excel("data/Ewe/selected transcribed audios.xlsx")
    print(df[['Filename', 'Full Filename']].head())
except Exception as e:
    print(f"Error reading excel: {e}")
