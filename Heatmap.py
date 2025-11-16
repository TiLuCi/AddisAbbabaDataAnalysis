import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
import seaborn as sns

# -------------------------------
# 1. Daten laden
# -------------------------------
df = pd.read_csv("Addis_Ababa_city_RTA.csv")

# nur kategoriale Spalten außer Severity
cat_cols = [
    c for c in df.columns
    if df[c].dtype == "object" and c != "Accident_severity"
]

# Container für Ergebnisse
crosstabs = {}
chi_results = {}
cramer_v = {}

# -------------------------------
# Hilfsfunktion: Cramér’s V
# -------------------------------
def cramers_v(confusion_matrix):
    chi2, _, _, _ = chi2_contingency(confusion_matrix)
    n = confusion_matrix.sum().sum()
    r, k = confusion_matrix.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

# -------------------------------
# 2. Analyse für jede kategorische Variable
# -------------------------------
for col in cat_cols:
    # Prozentverteilungen pro Unfall-Schweregrad
    normalized = pd.crosstab(df[col], df["Accident_severity"], normalize="columns") * 100
    crosstabs[col] = normalized

    # Rohdaten für Signifikanztests
    raw = pd.crosstab(df[col], df["Accident_severity"])

    # Chi²-Test
    chi2, p, dof, expected = chi2_contingency(raw)
    chi_results[col] = {"chi2": chi2, "p_value": p, "dof": dof}

    # Cramér’s V
    cramer_v[col] = cramers_v(raw)

# -------------------------------
# 3. Ergebnisse anzeigen
# Beispiel: Drivers_gender
# -------------------------------
print("\n==== Beispiel: Drivers_gender ====\n")
print(crosstabs["Drivers_gender"])
print("\nChi²-Test:", chi_results["Drivers_gender"])
print("Cramér's V:", cramer_v["Drivers_gender"])

# -------------------------------
# 4. Visualisierung
# automatische Heatmaps & Barplots
# -------------------------------

def plot_heatmap(col):
    plt.figure(figsize=(8, 5))
    sns.heatmap(crosstabs[col], annot=True, fmt=".1f", cmap="Blues")
    plt.title(f"Verteilung nach Unfall-Schweregrad: {col}")
    plt.tight_layout()
    plt.show()

def plot_bar(col):
    raw = pd.crosstab(df[col], df["Accident_severity"])
    raw.plot(kind="bar", figsize=(10, 5))
    plt.title(f"Absolute Häufigkeiten: {col}")
    plt.xlabel(col)
    plt.ylabel("Anzahl")
    plt.tight_layout()
    plt.show()

# Beispielplots
plot_heatmap("Drivers_gender")
plot_bar("Drivers_gender")

# -------------------------------
# 5. Optional: Ranking nach Einfluss
# -------------------------------
importance = (
    pd.Series(cramer_v)
    .sort_values(ascending=False)
    .rename("Cramers_V")
)

print("\n=== Einfluss-Ranking (Cramér’s V) ===\n")
print(importance)