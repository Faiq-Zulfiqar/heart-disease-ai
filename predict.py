"""
predict.py
Command line demo: predict heart disease risk for one patient.

Run `python train.py` first to create models/heart_model.joblib.

Examples:
    python predict.py --example                     # built-in sample patient
    python predict.py --interactive                 # type the values one by one
    python predict.py --age 63 --sex Male --cp "typical angina" --trestbps 145 \
        --chol 233 --fbs true --restecg "lv hypertrophy" --thalch 150 \
        --exang false --oldpeak 2.3 --slope downsloping --thal "fixed defect"
"""

import argparse
import os
import sys

import joblib

from heart_model import CATEGORIES, INPUT_COLS, OPTIONAL_COLS, predict_patient

# First patient of the dataset (Cleveland), used for --example
EXAMPLE = {"age": 63, "sex": "Male", "cp": "typical angina", "trestbps": 145,
           "chol": 233, "fbs": True, "restecg": "lv hypertrophy", "thalch": 150,
           "exang": False, "oldpeak": 2.3, "slope": "downsloping", "thal": "fixed defect"}

DESCRIPTIONS = {
    "age": "age in years", "sex": "Male / Female", "cp": "chest pain type",
    "trestbps": "resting blood pressure (mm Hg)", "chol": "serum cholesterol (mg/dl)",
    "fbs": "fasting blood sugar > 120 mg/dl (true/false)", "restecg": "resting ECG result",
    "thalch": "maximum heart rate during exercise", "exang": "exercise-induced angina (true/false)",
    "oldpeak": "ST depression during exercise", "slope": "slope of peak exercise ST segment",
    "thal": "thallium stress test result",
}


def ask_user():
    patient = {}
    print("Enter the patient's values. Press Enter to skip optional fields.\n")
    for col in INPUT_COLS:
        hint = DESCRIPTIONS[col]
        if col in CATEGORIES and col not in ("fbs", "exang", "sex"):
            hint += f" [{', '.join(CATEGORIES[col])}]"
        if col in OPTIONAL_COLS:
            hint += " (optional)"
        patient[col] = input(f"{col} - {hint}: ")
    return patient


def main():
    parser = argparse.ArgumentParser(description="Heart disease risk for one patient.")
    parser.add_argument("--model", default="models/heart_model.joblib")
    parser.add_argument("--threshold", type=float,
                        help="override the saved decision threshold")
    parser.add_argument("--example", action="store_true", help="use a sample patient")
    parser.add_argument("--interactive", action="store_true", help="type values one by one")
    for col in INPUT_COLS:
        parser.add_argument(f"--{col}", help=DESCRIPTIONS[col])
    args = parser.parse_args()

    if not os.path.exists(args.model):
        sys.exit(f"Model file '{args.model}' not found. Run `python train.py` first.")
    bundle = joblib.load(args.model)
    threshold = args.threshold if args.threshold is not None else bundle["threshold"]
    if not 0 < threshold < 1:
        sys.exit("--threshold must be between 0 and 1")

    if args.example:
        patient = EXAMPLE
    elif args.interactive:
        patient = ask_user()
    else:
        patient = {col: getattr(args, col) for col in INPUT_COLS}

    result = predict_patient(bundle["pipeline"], patient, threshold)

    print()
    if not result["ok"]:
        # Show only the errors; warnings about missing values do not matter
        # when no prediction is made
        print("Cannot predict because of invalid input:")
        for e in result["errors"]:
            print(f"  - {e}")
        sys.exit(1)
    for w in result["warnings"]:
        print(f"WARNING: {w}")

    label = "HIGH risk" if result["high_risk"] else "LOW risk"
    print(f"Probability of heart disease: {result['probability']:.1%}")
    print(f"Result: {label} (threshold {threshold})")
    print(f"Model: {bundle['model_name']}, trained {bundle['trained_on']}")
    print("\nStudent project: decision support only, NOT a medical diagnosis.")


if __name__ == "__main__":
    main()
