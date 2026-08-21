# Insurance_claim
# 🏥 Insurance Claim Approval Prediction

A Machine Learning project that predicts whether an insurance claim will be **approved or rejected** based on information such as the claimant's age, claim amount, and accident type.

The project compares **Decision Tree** and **Random Forest** classification algorithms and evaluates their performance using accuracy, classification reports, confusion matrix, ROC curve, and feature importance.

---

## 📌 Project Overview

Insurance companies receive a large number of claims and need efficient ways to assess them.

This project uses Machine Learning to predict the approval status of an insurance claim.

### Input Features

- **Age** – Age of the claimant
- **Claim Amount** – Amount requested in the insurance claim
- **Accident Type** – Type of accident (`car`, `home`, `workplace`)

### Target

- **Approved**
  - `1` → Claim Approved
  - `0` → Claim Rejected

---

## 🎯 Objectives

- Analyze insurance claim data
- Perform basic data exploration and visualization
- Handle categorical data using Label Encoding
- Train classification models
- Compare Decision Tree and Random Forest performance
- Evaluate the best-performing model
- Identify important features affecting claim approval

---

## 📂 Dataset

The dataset contains **1,000 insurance claim records** and 5 columns.

| Column | Description |
|---|---|
| `claim_id` | Unique ID of the insurance claim |
| `age` | Age of the claimant |
| `claim_amount` | Amount requested in the claim |
| `accident_type` | Type of accident |
| `approved` | Target variable indicating approval status |

### Accident Types

- Car
- Home
- Workplace

The dataset contains:

- **1,000 records**
- **507 approved claims**
- **493 rejected claims**

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

## 🤖 Machine Learning Models

Two classification algorithms were implemented:

### 1. Decision Tree Classifier

A Decision Tree is used to make predictions by splitting the data based on feature values.

**Accuracy: 63%**

### 2. Random Forest Classifier

Random Forest combines multiple decision trees to improve prediction performance and reduce overfitting.

**Accuracy: 68.5%**

### Model Comparison

| Model | Accuracy |
|---|---:|
| Decision Tree | 63.0% |
| Random Forest | **68.5%** |

Based on the test results, **Random Forest performed better** than the Decision Tree model.

---

## 🔄 Project Workflow

```text
Dataset
   ↓
Data Loading
   ↓
Data Exploration
   ↓
Data Cleaning
   ↓
Data Visualization
   ↓
Label Encoding
   ↓
Train-Test Split
   ↓
Model Training
   ↓
Decision Tree + Random Forest
   ↓
Model Evaluation
   ↓
Prediction
