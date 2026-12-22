
# Deep Learning-Based Hospital Healthcare Analytics and Patient Readmission Prediction System

## 1. Project Overview

This project uses Deep Learning techniques to predict
hospital patient readmission categories using an
Artificial Neural Network (ANN).

## 2. Dataset

Dataset Name: diabetic_data.csv

Target Column: readmitted

Target Categories:
- 'NO'
- '>30'
- '<30'

Dataset Source:
https://github.com/priyanithi876-ship-it/DEEP-LEARNING-BASED-HOSPITAL-HEALTHCARE-ANALYTICS-PATIENT-READMISSION-SYSTEM./blob/main/DATASET/diabetic_data.csv

## 3. Methodology

1. Data Collection
2. Exploratory Data Analysis
3. Data Cleaning and Preprocessing
4. Feature Representation
5. ANN Model Development
6. Model Training and Evaluation
7. Flask API Deployment

## 4. Deep Learning Model

Artificial Neural Network (ANN)

## 5. Technologies Used

- Python
- Pandas
- NumPy
- TensorFlow
- Scikit-learn
- Flask

## 6. Model Evaluation

Test Accuracy: 53.24%

Macro Precision: 45.48%

Macro Recall: 47.01%

Macro F1 Score: 45.45%

## 7. Deployment

The trained ANN model is integrated with Flask.

API Endpoints:
- GET /
- GET /health
- POST /predict

## 8. Installation

Install the required libraries:

pip install -r requirements.txt

Run the application:

python app.py

## 9. Future Improvements

- Improve minority-class prediction.
- Improve model performance.
- Test with more valid patient records.
- Develop a user-friendly interface.

## 10. Important Notice

This project is an academic demonstration.
It is not a substitute for professional medical judgement.
