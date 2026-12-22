# Deep Learning-Based Hospital Healthcare Analytics and Patient Readmission Prediction System

## 1. Project Overview

This project analyses hospital patient records and uses an Artificial
Neural Network (ANN) to predict patient readmission categories.

The target column is `readmitted`, with three classes:

-   `NO` -- the patient was not readmitted.
-   `>30` -- readmitted after more than 30 days.
-   `<30` -- readmitted within 30 days.

This is an academic machine-learning project, not a medical diagnosis
tool.

## 2. Objectives

-   Explore and understand hospital healthcare data.
-   Clean and preprocess numerical and categorical features.
-   Train and compare ANN models.
-   Evaluate the selected model.
-   Develop a Flask API for predictions.
-   Package the application using Docker.

## 3. Dataset

-   **Dataset file:** `diabetic_data.csv`
-   **Rows:** 101,766
-   **Columns:** 50
-   **Target:** `readmitted`
-   **Input features used:** 46

The dataset contains patient and hospital encounter information. Check
the dataset's original source and licence before redistributing the CSV
publicly.

## 4. Project Workflow

### Phase 1 -- Exploratory Data Analysis and Preprocessing

-   Load and inspect the dataset.
-   Examine data types, missing-value markers and duplicate records.
-   Explore readmission class distribution and selected features.
-   Preprocess numerical and categorical columns.
-   Encode the target labels.
-   Split the data into training, validation and test sets.
-   Save the preprocessor, label encoder and processed arrays.

### Phase 2 -- ANN Model Development

-   Train three ANN architectures with different hidden-layer
    configurations.
-   Select the best model using validation Macro F1.
-   Compare the selected ANN with a Logistic Regression baseline.
-   Evaluate the selected ANN on the test set.
-   Save the trained ANN model.

**Recorded ANN test results**

  Metric               Score
  ----------------- --------
  Accuracy            53.24%
  Macro Precision     45.48%
  Macro Recall        47.01%
  Macro F1-score      45.45%

**Per-class test results**

  Class     Precision   Recall   F1-score   Support
  ------- ----------- -------- ---------- ---------
  `<30`          0.20     0.36       0.26     2,151
  `>30`          0.48     0.41       0.44     6,988
  `NO`           0.68     0.64       0.66    11,014

These scores describe the evaluated test set and do not guarantee
performance on new patients.

### Phase 3 -- Flask API

The Flask application is in `app.py`.

  -----------------------------------------------------------------------
  Method                  Endpoint                Purpose
  ----------------------- ----------------------- -----------------------
  GET                     `/`                     API home response

  GET                     `/health`               Checks whether the API
                                                  is running

  POST                    `/predict`              Returns a readmission
                                                  prediction and class
                                                  probabilities
  -----------------------------------------------------------------------

The `/predict` endpoint expects a JSON object containing a `features`
dictionary with all raw input feature names expected by the saved
preprocessor.

**Request structure illustration**

``` json
{
  "features": {
    "race": "Caucasian",
    "gender": "Female"
  }
}
```

This is only a partial illustration, not a complete valid request.
Include every feature required by the API and use values matching the
expected feature types. Refer to the Phase 1 notebook and `app.py` for
the full input schema.

### Phase 4 -- Docker Deployment

Build the Docker image from the project root:

``` bash
docker build -t hospital-readmission-api .
```

Run the container:

``` bash
docker run -d -p 5000:5000 --name hospital-readmission-container hospital-readmission-api
```

Check the API:

``` text
http://localhost:5000/
http://localhost:5000/health
```

Stop and remove the container:

``` bash
docker stop hospital-readmission-container
docker rm hospital-readmission-container
```

## 5. Project Folder Structure

``` text
Hospital_Docker_Deployment/
├── app/
├── models/
│   ├── best_readmission_ann.keras
│   ├── label_encoder.pkl
│   └── preprocessor.pkl
├── screenshots/
│   ├── Phase1_EDA_Preprocessing/
│   ├── Phase2_ANN_Model/
│   ├── Phase3_Flask_API/
│   └── Phase4_Docker_Deployment/
├── app.py
├── diabetic_data.csv
├── IDS_mapping
├── Dockerfile
├── README.md
├── requirements.txt
└── test_api.py
```

The `app` folder may remain empty if the Flask application is maintained
in the root-level `app.py`. Do not include temporary folders such as
`__pycache__` in the submission.

## 6. Requirements

Install dependencies:

``` bash
pip install -r requirements.txt
```

The requirements file includes Flask, TensorFlow, NumPy, Pandas,
scikit-learn, Joblib, SciPy and Dill.

## 7. Run the Flask API Locally

From the project root, run:

``` bash
python app.py
```

The API is configured to run on port `5000`. Open
`http://localhost:5000/health` to check its health response.

## 8. Model and Preprocessing Files

-   `best_readmission_ann.keras` -- trained ANN model.
-   `preprocessor.pkl` -- fitted preprocessing object used to transform
    input features.
-   `label_encoder.pkl` -- fitted label encoder used to map predicted
    class indices to readmission labels.

Use the preprocessor and label encoder saved from the same training run
as the ANN model.

## 9. Limitations and Future Improvements

-   The dataset represents historical hospital encounters and may not
    reflect current clinical practice.
-   The target classes are imbalanced, and model performance differs
    across classes.
-   The model requires external validation before any real-world use.
-   Future work may include improved class-imbalance handling,
    probability calibration, explainability and secure deployment.

## 10. Disclaimer

This project is for academic and educational purposes only. It does not
provide medical advice, diagnosis or treatment recommendations.
Predictions must not be used to make patient-care decisions.

## 11. Submission Details

-   **Project title:** Deep Learning-Based Hospital Healthcare Analytics
    and Patient Readmission Prediction System
-   **Project type:** Data Science and Machine Learning Main Project
-   **Deployment:** Flask API with Docker

Before final submission, add your name, institution, guide details and
verified dataset source/licence information.
