# Insurance Claim Approval Prediction

An educational classification project comparing Decision Tree and Random Forest models using the repository's tabular insurance-claim dataset.

> **Important:** This dataset is illustrative and the model is not validated for underwriting, claim handling, or customer decisions. Do not use predictions to approve or reject real claims.

## Dataset

`insurance_claim_approval.csv` contains 1,000 rows and five columns:

| Column | Meaning |
|---|---|
| `claim_id` | Claim identifier; excluded from features |
| `age` | Numeric feature |
| `claim_amount` | Numeric feature |
| `accident_type` | Categorical feature |
| `approved` | Target: 1 approved, 0 rejected |

The checked-in data has 1,000 records, 507 positive labels and 493 negative labels. The audit found no missing values, duplicated rows or duplicated IDs. Validation runs again before each training session.

Only age, claim amount and accident type are available as predictors. Important real-world context such as policy wording, coverage, exclusions, liability, supporting evidence, documentation and fraud review is not included. This is a machine-learning demonstration, not a complete claim assessment system.

## Project files

- `1.py` — command-line training, evaluation and prediction.
- `Insurance_Claim_Approval_Prediction.ipynb` — exploratory notebook.
- `insurance_claim_approval.csv` — dataset.
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes local environments and generated model files.

## Setup (Windows PowerShell)

```powershell
git clone https://github.com/sanjay-balaji-g/Insurance_claim.git
cd Insurance_claim
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and evaluate

```powershell
python 1.py train
```

The script validates the CSV, creates a stratified 80/20 split, fits preprocessing only on training data, compares Decision Tree and Random Forest, and selects the model with the higher test ROC-AUC.

Generated local files:
- `insurance_claim_model.joblib` — fitted pipeline and model metadata.
- `model_metrics.json` — accuracy, ROC-AUC, confusion matrix and classification report.

## Predict an example

Train first, then:

```powershell
python 1.py predict --age 42 --claim-amount 12500 --accident-type car
```

The prediction is a model estimate, not a real insurance decision.

## Notebook

```powershell
jupyter notebook Insurance_Claim_Approval_Prediction.ipynb
```

## Methodology

- One-hot encode accident type rather than assigning an artificial numeric order.
- Use a scikit-learn Pipeline to prevent preprocessing leakage.
- Validate columns, target values, age and claim amount.
- Use stratified splitting and reproducible random seeds.
- Compare accuracy and ROC-AUC, and report confusion matrices and classification reports.

## Further work

Use a larger, representative and properly governed dataset; add justified policy and claim context; apply cross-validation and probability calibration; and evaluate model errors and fairness before any real deployment.

## Author

Sanjay Balaji
