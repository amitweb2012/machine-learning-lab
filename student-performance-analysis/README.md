# Student Performance Analysis & Prediction

End-to-end learning project based on the supplied `student_performance.csv`.
Includes exploratory data analysis, data validation, feature/target creation,
Random Forest classification, and model evaluation.

## Dataset

The CSV contains 10 records with student identity, gender, study hours,
attendance, and Math/Science/English marks.

## Target definition

The target is derived from the average of Math, Science, and English:

| Average marks | Category |
|---|---|
| Below 70 | Needs Improvement |
| 70 to below 80 | Average |
| 80 to below 90 | Good |
| 90 or above | Excellent |

Predictors are `study_hours`, `attendance`, and `gender`. Subject marks are
excluded from predictors because they define the target. Student name and ID
are also excluded.

## Structure

```text
student-performance-analysis/
├── data/
│   ├── student_performance.csv
│   └── processed/
├── notebooks/
├── src/
│   ├── eda.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
├── model_outputs/
├── requirements.txt
└── README.md
```

## Setup (macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run EDA

```bash
python src/eda.py
```

The script writes the cleaned CSV to `data/processed/` and displays charts.

## Train and evaluate

```bash
python src/train.py
```

The script runs Leave-One-Out cross-validation and prints accuracy, balanced
accuracy, classification report, and confusion matrix. It saves:

- `model_outputs/loocv_predictions.csv`
- `model_outputs/student_performance_model.joblib`

## Limitations

- Only 10 records are available. Accuracy is highly unstable; each error
  changes the score by 10 percentage points.
- The target is a rule-based category derived from exam marks, not an
  independent outcome.
- The supplied sample contains out-of-range scores. The model script repairs
  them using valid-value medians; verify source records before real use.
- This is an educational baseline, not a production-ready predictive model.
  Collect a much larger representative dataset and use a genuinely held-out
  test set before relying on predictions.
