# Diabetes Risk Prediction

A machine learning project that predicts diabetes risk using patient medical, demographic, and lifestyle features.

## Overview

The project uses **Logistic Regression** to classify patients into three diabetes risk categories:

* Low Risk
* Prediabetes
* High Risk

A **Streamlit** web interface allows users to enter patient information and receive a prediction.

## Features

The model uses the following patient attributes:

* Age and Gender
* BMI and Blood Pressure
* Fasting Glucose and Insulin Level
* HbA1c, Cholesterol and Triglycerides
* Physical Activity Level
* Daily Calorie and Sugar Intake
* Sleep Hours and Stress Level
* Family History of Diabetes
* Waist Circumference

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Jupyter Notebook
* Streamlit

## Project Structure

```text
Diabetes-Risk-Prediction/
├── Assets/
│   └── cover-pic.avif
├── Dataset/
│   └── diabetes_risk_dataset.csv
├── .gitignore
├── prediction_model.ipynb
├── diabetes_prediction_model.pkl
├── diabetes_prediction_client.py
├── README.md
└── requirements.txt
```

## Machine Learning Workflow

```text
Dataset
   ↓
Preprocessing
   ↓
Feature Encoding & Scaling
   ↓
Logistic Regression
   ↓
Model Evaluation
   ↓
Saved Model (.pkl)
   ↓
Streamlit Application
   ↓
Risk Prediction
```

## Run Locally

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit
```
OR
```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run diabetes_prediction_client.py
```

Make sure `diabetes_prediction_model.pkl` is available in the expected project directory.

## Output

The application displays the predicted diabetes risk category:

```text
Low Risk
Prediabetes
High Risk
```

## Disclaimer

This project is developed for **educational purposes**. The predictions should not be considered a medical diagnosis or a replacement for professional medical advice.

## Author

**Diabetes Risk Prediction Project**
Developed using Python, Machine Learning and Streamlit.
