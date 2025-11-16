import pandas as pd
import numpy as np

df = pd.read_csv("Addis_Ababa_city_RTA.csv")

# -----------------------------
# Robuste Stunde-Extraktion
# -----------------------------
df["Hour"] = (
    df["Time"]
    .astype(str)
    .str.extract(r"(\d{1,2})")
    .astype(float)
)
df.loc[df["Hour"] > 23, "Hour"] = np.nan

# -----------------------------
# Spalten validieren
# -----------------------------
required_cols = ["Area_accident_occured", "Types_of_Junction"]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(
            f"Spalte '{col}' nicht gefunden! "
            f"Verfügbare Spalten: {list(df.columns)}"
        )

# -----------------------------
# Top-Werte pro Severity
# -----------------------------
severities = df["Accident_severity"].unique()

def top_by_severity(col, topn=10):
    result = {}
    for sev in severities:
        vals = (
            df[df["Accident_severity"] == sev][col]
            .value_counts()
            .head(topn)
        )
        result[sev] = vals
    return result

top_hours = top_by_severity("Hour")
top_area = top_by_severity("Area_accident_occured")
top_junction = top_by_severity("Types_of_Junction")

# -----------------------------
# Ausgabe
# -----------------------------
def print_results(title, data):
    print(f"\n====== {title} ======")
    for sev, series in data.items():
        print(f"\n--- {sev} ---")
        print(series)

print_results("Top Stunden", top_hours)
print_results("Top Areas", top_area)
print_results("Top Kreuzungen", top_junction)
