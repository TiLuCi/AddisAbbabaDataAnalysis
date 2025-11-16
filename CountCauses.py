import pandas as pd

# Daten aus Excel holen
df = pd.read_csv("Addis_Ababa_city_RTA.csv")

# Schweregrade definieren als Buckets zur Auswertung
severities = df["Accident_severity"].unique()

#Gründe für Unfall definieren und nach Schwere ordnen
top_causes = {}

for sev in severities:
    subset = df[df["Accident_severity"] == sev]

    # Häufigkeiten der Ursachen
    counts = subset["Cause_of_accident"].value_counts()

    # Speichern der Top X Ursachen
    top_causes[sev] = counts.head(10)

# Ausgabe in Konsole
for sev, causes in top_causes.items():
    print(f"\n=== Top Ursachen für {sev} ===")
    print(causes)