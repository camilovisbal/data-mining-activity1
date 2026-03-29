#  Student Dropout Prediction — Synthetic Dataset

**Activity I · Supervised vs Unsupervised Learning**  
**Data Mining · Universidad de la Costa**  
**Prof. José Escorcia-Gutierrez, Ph.D.**

---

##  Overview

This repository contains a **synthetic dataset** that simulates historical records of university students for the purpose of predicting early dropout during the first academic year. The dataset was generated as part of Activity I of the Data Mining course, which asks students to analyze which Machine Learning model is most appropriate for a binary classification problem (dropout: yes/no).

**Proposed model:** Logistic Regression (Supervised Learning — Binary Classification)

---

##  Repository Structure

```
├── student_dropout_dataset.csv   # Main dataset (600 records)
├── generate_dataset.py           # Python script used to generate the dataset
└── README.md                     # This file
```

---

##  Dataset Description

| Property | Value |
|----------|-------|
| **Total records** | 600 |
| **Total features** | 12 (+ target variable) |
| **Dropout rate** | ~52% Yes / ~48% No |
| **Null values** | Yes (~5% per applicable column) |
| **Outliers** | Yes (~1-2% per numeric column) |
| **Categorical variables** | Yes (gender, place_of_origin, socioeconomic_level) |

---

##  Variables

### Demographic Variables

| Column | Type | Description | Values / Range |
|--------|------|-------------|----------------|
| `student_id` | string | Unique student identifier | CUC0001 – CUC0600 |
| `age` | integer | Student age at enrollment | 16 – 35 (outliers: 12–75) |
| `gender` | categorical | Gender identity | Male, Female, Non-binary, Prefer not to say |
| `place_of_origin` | categorical | City of origin | 12 Colombian cities |

### Academic Variables

| Column | Type | Description | Values / Range |
|--------|------|-------------|----------------|
| `highschool_gpa` | float | High school grade average | 0.0 – 10.0 (Colombian scale) |
| `admission_score` | integer | University admission test score | 100 – 500 (ICFES-like) |
| `first_semester_gpa` | float | Average grade in first semester | 0.0 – 10.0 |

### Financial Variables

| Column | Type | Description | Values / Range |
|--------|------|-------------|----------------|
| `socioeconomic_level` | categorical | Socioeconomic stratum | Low, Medium-Low, Medium, Medium-High, High |
| `scholarship` | binary (int) | Has a scholarship | 0 = No, 1 = Yes |
| `loan` | binary (int) | Has a student loan | 0 = No, 1 = Yes |
| `financial_aid` | float | Has financial aid | 0 = No, 1 = Yes (nullable) |

### Target Variable

| Column | Type | Description | Values |
|--------|------|-------------|--------|
| `dropout` | binary (int) | Student dropped out | 0 = No, 1 = Yes |
| `dropout_label` | string | Human-readable version | "No", "Yes" |

---

##  Null Values

Null values were **intentionally introduced** to simulate real-world data quality issues. Approximately **5% of records** in the following columns contain `NaN`:

| Column | # Nulls | Reason |
|--------|---------|--------|
| `age` | ~30 | Missing registration data |
| `highschool_gpa` | ~30 | Student transferred from abroad |
| `admission_score` | ~30 | Exempt admission categories |
| `first_semester_gpa` | ~30 | Enrolled mid-year, no full record |
| `socioeconomic_level` | ~30 | Self-reported, optional field |
| `financial_aid` | ~30 | Aid information not disclosed |

**Method:** Using `numpy.nan` assigned to randomly selected indices via `np.random.choice()`.

---

##  Outliers

Outliers were **intentionally introduced** to simulate erroneous data entry and edge cases:

| Column | Low Outliers | High Outliers | Description |
|--------|-------------|--------------|-------------|
| `highschool_gpa` | 0.3 – 0.8 | 9.9 – 10.0 | Abnormally low/perfect grades |
| `admission_score` | 20 – 45 | 490 – 500 | Near-zero or near-maximum test scores |
| `first_semester_gpa` | 0.1 – 0.5 | 9.8 – 10.0 | Extreme academic performance |
| `age` | 12 – 13 | 62 – 75 | Data entry errors / exceptional cases |

**Method:** Directly assigned extreme values to randomly selected rows using `numpy.random.choice()`.

---

##  How to Generate the Dataset

**Requirements:**
```bash
pip install pandas numpy
```

**Run:**
```bash
python generate_dataset.py
```

The script will output `student_dropout_dataset.csv` with the complete dataset and print a summary report to the terminal.

---

##  ML Context

The dropout label was generated using a **probabilistic model** based on realistic risk factors:

- Students with `first_semester_gpa < 4.0` have a significantly higher dropout probability (+35%)
- Students from `Low` or `Medium-Low` socioeconomic levels have increased risk (+15%)
- Students with neither scholarship nor financial aid have increased risk (+10%)
- Having a loan slightly reduces dropout probability (-5%), simulating financial commitment
- Students aged 25+ have slightly higher dropout probability (+8%)

This design ensures the dataset has **realistic statistical properties** suitable for training and evaluating a Logistic Regression classifier.

---

##  Group Members

| Paba de la Hoz Julian 
| Llamas Quintero Adrian
| Visbal Beltran Camilo
| De Los Reyes Castro Roberto 18038


*Universidad de la Costa · Department of Computer Science and Electronics · 2025*
