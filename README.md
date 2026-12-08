# Heart Disease Prediction from Clinical Measurements

**Course:** Artificial Intelligence, Group Project (Category A: Machine Learning)
**Instructors:** Asif Ahsan, M. Ahsan Shakeel
**University:** The University of Lahore

This project predicts whether a patient has heart disease from routine clinical measurements (age, chest pain type, blood pressure, cholesterol, exercise test results and so on). It is a binary classification task. The model is meant as **decision support for a doctor**, for example to flag patients who should get further tests. It is not a diagnosis tool.

## Group Members

| Name | SAP ID | GitHub username |
|---|---|---|
| Areeba Saleem | 70149405 | areebasaleem11 |
| Hassaan Rauf | 70149377 | hrauf297-cell |
| Muhammad Faiq | 70149233 | Faiq-Zulfiqar |
| Aniq Irfan | 70149244 | Aniq224 |

## Dataset

- **Name:** Heart Disease dataset, UCI Machine Learning Repository
- **Source:** https://archive.ics.uci.edu/dataset/45/heart+disease
- **CSV copy used:** Kaggle "UCI Heart Disease Data" by Redwan Sony: https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
- **File in this repo:** `heart_disease_uci.csv` (920 patients, 16 columns)
- **Hospitals:** Cleveland, Hungary, Switzerland, VA Long Beach
- **Target:** `num` (0 to 4) converted to a binary `target` (0 = no disease, 1 = disease)
- **Class balance:** about 55% disease, 45% no disease

The data is real, public and anonymised.

## Repository Contents

| File | Description |
|---|---|
| `heart_disease_detection.ipynb` | Main notebook: data preparation, models, tuning, evaluation, neural network, fairness, threshold analysis |
| `heart_model.py` | Shared code: data loading, leakage-free pipeline, model settings, input validation |
| `train.py` | Trains one model, evaluates it on the test set and saves it to `models/` |
| `predict.py` | Command line demo for one patient |
| `app.py` | Web demo (Streamlit) |
| `heart_disease_uci.csv` | Dataset |
| `requirements.txt` / `environment.yml` | Required libraries (pip / Conda) |
| `Heart_Disease_Final_Report.pdf` | Final project report |
| `part5_deployment_monitoring.md` | Note on how the model would be deployed and monitored |

## How to Run

### 1. Set up the environment

With pip (Python 3.10 or newer):
```bash
git clone https://github.com/Faiq-Zulfiqar/heart-disease-ai.git
cd heart-disease-ai
pip install -r requirements.txt
```

Or with Conda:
```bash
conda env create -f environment.yml
conda activate heart-disease-ai
```

### 2. Train the model

```bash
python train.py
```

This trains the tuned XGBoost (best parameters from the notebook), prints 5-fold cross-validation and test results, a threshold table and results by sex, and saves the model to `models/heart_model.joblib`. It takes a few seconds.

Other options:
```bash
python train.py --model logreg                 # Elastic Net logistic regression
python train.py --model random_forest
python train.py --param max_depth=4            # change any model parameter
python train.py --threshold 0.3                # flag patients above 30% risk
```

### 3. Run the demo

Command line:
```bash
python predict.py --example                    # sample patient
python predict.py --interactive                # type the values one by one
python predict.py --age 63 --sex Male --cp "typical angina" --trestbps 145 --chol 233 \
    --fbs true --restecg "lv hypertrophy" --thalch 150 --exang false --oldpeak 2.3 \
    --slope downsloping --thal "fixed defect"
```

Web app:
```bash
streamlit run app.py
```

### Edge cases handled by the demo

| Input | What happens |
|---|---|
| Missing required value (`age`, `sex`, `cp`) | No prediction, error message |
| Missing optional value | Filled by the pipeline's imputer, with a warning |
| More than 4 values missing | Prediction with an extra warning |
| Text where a number is expected, unknown category | No prediction, error lists the allowed values |
| Impossible value (e.g. cholesterol 5000, age 150) | No prediction, error message |
| Cholesterol or blood pressure = 0 | Treated as "not measured", the same rule as in training |
| Possible but unusual value (e.g. age 85) | Prediction, with a warning that it is outside the training data range |
| Model file not found | Clear message to run `train.py` first |

### 4. Run the notebook

Open `heart_disease_detection.ipynb` in Jupyter or Google Colab (upload `heart_disease_uci.csv` next to it) and choose **Run all**. The grid and random searches take a few minutes. The notebook was checked with Python 3.11 and scikit-learn 1.6.1; other versions can give slightly different numbers.

## Method Summary

1. **Problem framing:** binary classification; success metrics are F1-score, recall and ROC-AUC (a missed patient costs more than a false alarm).
2. **Preprocessing:** `id` and `ca` (66% missing) dropped. Impossible zeros in cholesterol and blood pressure treated as missing. Median/most-frequent imputation, `RobustScaler` and one-hot encoding, all inside a scikit-learn `Pipeline` and `ColumnTransformer` fitted on training data only (no leakage).
3. **Feature work:** new feature `hr_pct` = max heart rate / (220 - age). The hospital column `dataset` was dropped so the model learns the disease, not the hospital.
4. **Split:** 80/20 stratified train/test (736 / 184 patients). The test set is used only for final evaluation.
5. **Models:** Gaussian Naive Bayes, Decision Tree, Random Forest, AdaBoost, XGBoost, and Logistic Regression with Ridge, Lasso and Elastic Net penalties.
6. **Tuning:** grid search (Random Forest, AdaBoost, Logistic Regression) and random search with 50 trials (XGBoost), using 5-fold stratified cross-validation and ROC-AUC.
7. **Neural network and unsupervised learning:** a Keras MLP (dropout, L2 regularization, early stopping), PCA and k-means clustering, permutation importance, and a fairness check by sex.
8. **Threshold and uncertainty:** missed patients vs false alarms at thresholds 0.2 to 0.7, and bootstrap 95% intervals for test ROC-AUC.

## Results (held-out test set, 184 patients)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| XGBoost (tuned) | 0.821 | 0.847 | 0.913 |
| Random Forest (tuned) | 0.804 | 0.829 | 0.904 |
| AdaBoost (tuned) | 0.815 | 0.837 | 0.901 |
| Logistic Regression (tuned) | 0.799 | 0.825 | 0.901 |
| MLP (Keras) | 0.826 | 0.849 | 0.896 |

The four tuned models are within 0.003 cross-validated ROC-AUC of each other, so their differences are smaller than the fold-to-fold variation. The best model, XGBoost, found 91 of 102 diseased patients and missed 11. The most important predictors were chest pain type, exercise-induced angina, ST depression, maximum heart rate and age.

## Limitations and Responsible AI

This model is a student project and **must not be used to diagnose patients**.

**Bias and fairness**
- The data is 78% male, and the disease rate differs strongly (63% in men, 26% in women). The model uses `sex` as one of its strongest features.
- On the test set, XGBoost falsely flagged 38% of healthy men but only 1 of 27 healthy women. The female results rest on only 35 patients (8 diseased), so they are very uncertain.
- The data comes from four hospitals in the US and Europe, collected in the 1980s. It may not represent patients in Pakistan or today's patients.

**Failure cases**
- The model misses some diseased patients (11 of 102 at threshold 0.5). Lowering the threshold reduces misses but raises false alarms (see notebook Section 5).
- `thal` and `slope` were missing for many patients and were imputed, so predictions that rely on them are less reliable.
- Patients outside the training range (for example older than 77) get a prediction, but the model has never seen such patients; the demo warns about this.

**Privacy**
- The dataset is public and anonymised. In real use, patient data is sensitive health information: inputs must not be stored with names or ID numbers, access must be limited, and the hospital's data protection rules apply.
- The demo runs locally and does not save or send any patient input.

**Misuse**
- The output must not be used to deny treatment, insurance or employment, and must not replace a doctor's assessment.
- A "low risk" result can give false reassurance to a patient who actually has symptoms.
- Using the tool on a different population without re-validating it could lead to wrong decisions.

## AI Assistance Disclosure

We used **Claude (Anthropic)** as an AI assistant for coding help, including the demo scripts (`heart_model.py`, `train.py`, `predict.py`, `app.py`) and the notebook Section 5 code. Every member has reviewed this code and is able to explain it.

The report text was written entirely by the group members, without AI writing tools.

## References

- Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, R. Heart Disease. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/45/heart+disease
- Sony, R. UCI Heart Disease Data. Kaggle. https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
- scikit-learn: https://scikit-learn.org
- XGBoost: https://xgboost.readthedocs.io
- TensorFlow / Keras: https://www.tensorflow.org
- Streamlit: https://streamlit.io
- pandas, NumPy, Matplotlib, Seaborn, joblib
