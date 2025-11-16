import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

# -------------------------------
# Daten laden
# -------------------------------
df = pd.read_csv("Addis_Ababa_city_RTA.csv")

# alle kategorialen Spalten außer Accident_severity
cat_cols = [
    c for c in df.columns
    if df[c].dtype == 'object' and c != 'Accident_severity'
]

# -------------------------------
# Cramer's V Funktion
# -------------------------------
def cramers_v(conf_matrix):
    chi2, _, _, _ = chi2_contingency(conf_matrix)
    n = conf_matrix.sum().sum()
    r, k = conf_matrix.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

# -------------------------------
# Cramér’s V für jede Variable berechnen
# -------------------------------
cramer_scores = {}

for col in cat_cols:
    table = pd.crosstab(df[col], df["Accident_severity"])
    cramer_scores[col] = cramers_v(table)

# -------------------------------
# Ranking erstellen
# -------------------------------
ranking = (
    pd.Series(cramer_scores)
    .sort_values(ascending=False)
    .rename("Cramers_V")
)

print("=== Ranking des Einflusses auf die Unfall-Schwere ===")
print(ranking)