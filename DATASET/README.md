# Dataset README -- Diabetic Patient Readmission Dataset

## 1. Dataset Name

**File name:** `diabetic_data.csv`

**Project:** Deep Learning-Based Hospital Healthcare Analytics and
Patient Readmission Prediction System

## 2. Dataset Description

This dataset contains hospital encounter records for patients with
diabetes. It includes information about patient encounters, admission
and discharge details, diagnoses, medications, and selected clinical and
demographic attributes.

The dataset is intended for educational data-analysis and
predictive-modelling work. It should not be used to make clinical
decisions or to replace advice from qualified healthcare professionals.

## 3. Target Variable

The target column for this project is **`readmitted`**.

  -----------------------------------------------------------------------
  Value                               Meaning
  ----------------------------------- -----------------------------------
  `NO`                                The patient was not readmitted
                                      during the outcome period
                                      represented by the dataset.

  `>30`                               The patient was readmitted after
                                      more than 30 days.

  `<30`                               The patient was readmitted within
                                      30 days.
  -----------------------------------------------------------------------

This is a three-class classification target. Keep the three labels
separate unless a documented project decision specifies otherwise.

## 4. Dataset Loading

Load the CSV file using Pandas:

``` python
import pandas as pd

df = pd.read_csv("diabetic_data.csv")

print(df.head())
print("Dataset shape:", df.shape)
print(df.info())
```

Make sure the CSV file is stored in the notebook's working directory, or
provide the correct file path.

## 5. Data Quality Considerations

Before analysis or modelling, check the following:

-   Missing values represented as actual null values.
-   Unknown values represented by `?` in some fields.
-   Duplicate records.
-   Data types and unusual values.
-   Identifier columns that should not be treated as ordinary predictive
    features.
-   Categorical columns with many distinct values.
-   Class distribution of the `readmitted` target.

Example checks:

``` python
# Convert question-mark markers to missing values for inspection
df = df.replace("?", pd.NA)

print("Dataset shape:", df.shape)
print("Missing values:")
print(df.isnull().sum())

print("Duplicate rows:", df.duplicated().sum())
print("Readmission class counts:")
print(df["readmitted"].value_counts(dropna=False))
```

Do not remove records or columns automatically. First document the
amount of missing data and assess whether each field is useful.

## 6. Important Preprocessing Notes

1.  Separate the target (`readmitted`) from the input features.
2.  Review missing and unknown values and choose an appropriate
    treatment.
3.  Review identifier fields and decide whether they should be excluded.
4.  Encode categorical features using a suitable method.
5.  Scale numerical features when required by the selected model.
6.  Split the data into training and testing sets.
7.  Fit imputers, encoders, scalers, and feature-selection steps using
    training data only. Apply the fitted transformations to test data to
    avoid data leakage.
8.  Check class imbalance and consider suitable evaluation measures,
    including per-class precision, recall, and F1-score.

## 7. Responsible Use and Privacy

-   Treat the data as sensitive healthcare-related information.
-   Do not attempt to identify individual patients.
-   Do not publish patient-level records in a public repository.
-   Follow the dataset's original licence, terms of use, and
    institutional requirements.
-   Present model results as educational research, not as medical advice
    or a clinical diagnosis.

## 8. Source and Citation

Record the exact source from which `diabetic_data.csv` was obtained,
including the dataset title, publisher or author, URL, access date, and
licence or usage terms.

**Source details to complete:** - Dataset source: \[Enter the original
source\] - Dataset URL: \[Enter the source URL\] - Access date: \[Enter
the date\] - Licence / usage terms: \[Enter the applicable terms\]

Do not claim a source or licence unless it has been verified.

## 9. File Placement

Keep the dataset file in the Phase 1 folder:

``` text
Hospital_Healthcare_Readmission_Prediction/
└── Phase_1/
    ├── diabetic_data.csv
    ├── Phase_1_EDA_Preprocessing.ipynb
    ├── README.md
    └── DATASET_README.md
```

## 10. Note

The exact number of rows, columns, and field descriptions should be
taken from the `diabetic_data.csv` file used in this project. Record the
actual values produced by the notebook rather than copying figures from
another version of the dataset.
