"""
Synthetic Dataset Generator — Student Dropout Prediction
Activity I · Data Mining · Universidad de la Costa
"""

import numpy as np
import pandas as pd
import random

# ─── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

N = 600  # number of records (> 500 required)

# ─── 1. DEMOGRAPHIC VARIABLES ──────────────────────────────────────────────────
ages = np.random.normal(loc=19.5, scale=2.0, size=N).clip(16, 35).round().astype(int)

genders = np.random.choice(
    ["Male", "Female", "Non-binary", "Prefer not to say"],
    size=N,
    p=[0.47, 0.48, 0.03, 0.02]
)

cities = [
    "Barranquilla", "Bogotá", "Medellín", "Cartagena",
    "Cali", "Santa Marta", "Montería", "Bucaramanga",
    "Pereira", "Cúcuta", "Valledupar", "Sincelejo"
]
places_of_origin = np.random.choice(cities, size=N, p=[
    0.30, 0.15, 0.12, 0.10, 0.08, 0.07,
    0.04, 0.04, 0.03, 0.03, 0.02, 0.02
])

# ─── 2. ACADEMIC VARIABLES ─────────────────────────────────────────────────────
# High school GPA: 0–10 scale
hs_gpa = np.random.normal(loc=7.2, scale=1.2, size=N).clip(2.0, 10.0).round(2)

# Admission test score: 100–500 (ICFES-like scale)
admission_score = np.random.normal(loc=310, scale=55, size=N).clip(100, 500).round(0).astype(int)

# First semester GPA: 0–10 scale (correlated with hs_gpa)
first_sem_gpa = (
    0.45 * hs_gpa
    + 0.30 * (admission_score / 50)
    + np.random.normal(0, 0.9, N)
).clip(0.0, 10.0).round(2)

# ─── 3. FINANCIAL VARIABLES ────────────────────────────────────────────────────
socioeconomic_levels = np.random.choice(
    ["Low", "Medium-Low", "Medium", "Medium-High", "High"],
    size=N,
    p=[0.22, 0.28, 0.30, 0.14, 0.06]
)

scholarship = np.random.choice([0, 1], size=N, p=[0.65, 0.35])
loan        = np.random.choice([0, 1], size=N, p=[0.60, 0.40])
financial_aid = np.random.choice([0, 1], size=N, p=[0.70, 0.30])

# ─── 4. DROPOUT LABEL (dependent variable) ─────────────────────────────────────
# Dropout probability is higher when:
#   - first_sem_gpa < 5.0
#   - socioeconomic_level is Low/Medium-Low
#   - no scholarship, no financial aid
#   - low admission score

def compute_dropout_prob(row):
    p = 0.20  # base probability

    # Academic risk factors
    if row["first_semester_gpa"] < 4.0:
        p += 0.35
    elif row["first_semester_gpa"] < 6.0:
        p += 0.20

    if row["highschool_gpa"] < 6.0:
        p += 0.10

    if row["admission_score"] < 250:
        p += 0.10

    # Financial risk factors
    if row["socioeconomic_level"] in ["Low", "Medium-Low"]:
        p += 0.15
    if row["scholarship"] == 0 and row["financial_aid"] == 0:
        p += 0.10
    if row["loan"] == 1:
        p -= 0.05  # loans can help retention slightly

    # Demographic
    if row["age"] >= 25:
        p += 0.08

    return np.clip(p, 0.0, 0.95)

df = pd.DataFrame({
    "student_id":           [f"CUC{str(i+1).zfill(4)}" for i in range(N)],
    "age":                  ages,
    "gender":               genders,
    "place_of_origin":      places_of_origin,
    "highschool_gpa":       hs_gpa,
    "admission_score":      admission_score,
    "first_semester_gpa":   first_sem_gpa,
    "socioeconomic_level":  socioeconomic_levels,
    "scholarship":          scholarship,
    "loan":                 loan,
    "financial_aid":        financial_aid,
})

dropout_probs = df.apply(compute_dropout_prob, axis=1)
df["dropout"] = (np.random.uniform(0, 1, N) < dropout_probs).astype(int)
df["dropout_label"] = df["dropout"].map({1: "Yes", 0: "No"})

# ─── 5. INTRODUCE NULL VALUES (~5% per numeric column) ─────────────────────────
null_cols = ["highschool_gpa", "admission_score", "first_semester_gpa",
             "socioeconomic_level", "age", "financial_aid"]

for col in null_cols:
    n_nulls = int(N * 0.05)
    null_indices = np.random.choice(N, size=n_nulls, replace=False)
    df.loc[null_indices, col] = np.nan

# ─── 6. INTRODUCE OUTLIERS (~2% of numeric columns) ────────────────────────────
# highschool_gpa outliers: impossibly low (0.5) or high (10.5)
outlier_hs = np.random.choice(df.dropna(subset=["highschool_gpa"]).index, size=8, replace=False)
df.loc[outlier_hs[:4], "highschool_gpa"] = np.random.choice([0.3, 0.5, 0.8], size=4)
df.loc[outlier_hs[4:], "highschool_gpa"] = np.random.choice([9.9, 10.0], size=4)

# admission_score outliers
outlier_adm = np.random.choice(df.dropna(subset=["admission_score"]).index, size=8, replace=False)
df.loc[outlier_adm[:4], "admission_score"] = np.random.choice([20, 35, 45], size=4)
df.loc[outlier_adm[4:], "admission_score"] = np.random.choice([490, 498, 500], size=4)

# first_semester_gpa outliers
outlier_gpa = np.random.choice(df.dropna(subset=["first_semester_gpa"]).index, size=8, replace=False)
df.loc[outlier_gpa[:4], "first_semester_gpa"] = np.random.choice([0.1, 0.2, 0.5], size=4)
df.loc[outlier_gpa[4:], "first_semester_gpa"] = np.random.choice([9.8, 9.9, 10.0], size=4)

# age outliers
outlier_age = np.random.choice(df.dropna(subset=["age"]).index, size=6, replace=False)
df.loc[outlier_age[:3], "age"] = np.random.choice([12, 13], size=3)
df.loc[outlier_age[3:], "age"] = np.random.choice([62, 70, 75], size=3)

# ─── 7. EXPORT ─────────────────────────────────────────────────────────────────
output_path = "student_dropout_dataset.csv"
df.to_csv(output_path, index=False)

# ─── 8. SUMMARY REPORT ─────────────────────────────────────────────────────────
print("=" * 60)
print("  SYNTHETIC DATASET — STUDENT DROPOUT PREDICTION")
print("=" * 60)
print(f"\n  Total records    : {len(df)}")
print(f"  Total features   : {len(df.columns) - 1} (+ target)")
print(f"\n  Dropout rate     : {df['dropout_label'].value_counts(normalize=True).get('Yes', 0)*100:.1f}% Yes")
print(f"                     {df['dropout_label'].value_counts(normalize=True).get('No', 0)*100:.1f}% No")
print(f"\n  Null values per column:")
print(df.isnull().sum().to_string())
print(f"\n  File saved to    : {output_path}")
print("=" * 60)

# Verify dtypes
print("\nColumn types:")
print(df.dtypes.to_string())
