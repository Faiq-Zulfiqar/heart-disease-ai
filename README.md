# Heart Disease Prediction from Clinical Measurements

**Course:** Artificial Intelligence, Group Project (Category A: Machine Learning)
**University:** The University of Lahore

This project predicts whether a patient has heart disease from routine clinical measurements (age, chest pain type, blood pressure, cholesterol, exercise test results and so on). It is a binary classification task.
## Group Members

| Name | SAP ID | GitHub username |
|---|---|---|
| Areeba Saleem | 70149405 | areebasaleem11 |
| Hassaan Rauf | 70149377 | hrauf297-cell |
| Faiq Zulfiqar | 70149233 | Faiq-Zulfiqar |
| Aniq Irfan | 70149244 | Aniq224 |

## Dataset

- **Name:** Heart Disease dataset, UCI Machine Learning Repository
- **Source:** https://archive.ics.uci.edu/dataset/45/heart+disease
- **CSV copy used:** Kaggle "UCI Heart Disease Data" by Redwan Sony: https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
- **File in this repo:** `heart_disease_uci.csv` (920 patients, 16 columns)
- **Hospitals:** Cleveland, Hungary, Switzerland, VA Long Beach
- **Target:** `num` (0 to 4) converted to a binary `target` (0 = no disease, 1 = disease)
- **Class balance:** about 55% disease, 45% no disease

The data is public and anonymised.

## Repository Contents

| File | Description |
|---|---|
| `heart_disease_detection.ipynb` | Main notebook: data preparation, models, tuning and evaluation |
| `heart_disease_uci.csv` | Dataset |
| `environment.yml` | Conda environment with all required libraries |
| `Project_Proposal_Part1.pdf` | One-page project proposal |
| `Gini Impurity (heart disease).pdf` | Hand-worked Gini split calculation |
| `Mid_Semester_Progress_Report.pdf` | Mid-semester progress report |

## How to Run

### Option A: Google Colab (easiest, no installation)

1. Open https://colab.research.google.com and choose **File > Upload notebook**. Upload `heart_disease_detection.ipynb`.
2. Click the **Files** icon on the left and upload `heart_disease_uci.csv` into the same folder as the notebook (the default `/content` folder).
3. Choose **Runtime > Run all**.

All required libraries (pandas, scikit-learn, XGBoost, seaborn) are already installed in Colab. Colab may use a newer scikit-learn version than the one we tested, so the metrics can differ slightly from the table below. Uploaded files are deleted when the Colab session ends, so upload the CSV again in a new session.

### Option B: Local machine (Conda)

1. Clone the repository:
   ```bash
   git clone https://github.com/Faiq-Zulfiqar/heart-disease-prediction-ml.git
   cd heart-disease-prediction-ml
   ```
2. Create and activate the environment:
   ```bash
   conda env create -f environment.yml
   conda activate heart-disease-ml
   ```
3. Start Jupyter and open the notebook:
   ```bash
   jupyter notebook heart_disease_detection.ipynb
   ```
4. Choose **Kernel > Restart & Run All**. Keep `heart_disease_uci.csv` in the same folder as the notebook.

The notebook was checked with Python 3.11 and scikit-learn 1.6.1 and runs from top to bottom without errors. The grid and random searches take a few minutes.

## Method Summary

1. **Problem framing:** binary classification, success metrics are F1-score and ROC-AUC (a missed patient costs more than a false alarm).
2. **Preprocessing:** `id` and `ca` (66% missing) dropped. Impossible zeros in cholesterol and blood pressure treated as missing. Median/most-frequent imputation, `RobustScaler` and one-hot encoding, all inside a scikit-learn `Pipeline` and `ColumnTransformer` fitted on training data only (no leakage).
3. **Feature work:** new feature `hr_pct` = max heart rate / (220 - age). The hospital column `dataset` was dropped so the model learns the disease, not the hospital.
4. **Split:** 80/20 stratified train/test (736 / 184 patients). The test set is used only for final evaluation.
5. **Models:** Gaussian Naive Bayes, Decision Tree, Random Forest, AdaBoost, XGBoost, and Logistic Regression with Ridge, Lasso and Elastic Net penalties.
6. **Tuning:** grid search (Random Forest, AdaBoost, Logistic Regression) and random search with 50 trials (XGBoost), using 5-fold stratified cross-validation and ROC-AUC.

## Results (held-out test set, 184 patients)

| Model (tuned) | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| XGBoost | 0.821 | 0.847 | 0.913 |
| Random Forest | 0.804 | 0.829 | 0.904 |
| AdaBoost | 0.815 | 0.837 | 0.901 |
| Logistic Regression | 0.799 | 0.825 | 0.901 |

The four tuned models are within 0.003 cross-validated ROC-AUC of each other, so their differences are smaller than the fold-to-fold variation. The best model, XGBoost, found 91 of 102 diseased patients and missed 11. The most important predictors were chest pain type, exercise-induced angina, ST depression, maximum heart rate and age.

## Limitations and Responsible Use

This model is a student project and **must not be used to diagnose patients**.

- **Small dataset:** only 920 patients, so results can change with a different split.
- **Bias:** the model uses `sex` and the data comes from four hospitals, so it may not work equally well for other groups or populations.
- **Missing data:** `thal` and `slope` had many missing values that were imputed.
- **Failure cases:** the model misses some diseased patients (11 of 102 on the test set).

## AI Assistance Disclosure

We used **Claude (Anthropic)** as an AI assistant for coding help while building this project. The rest of the project work was done by the group members. Every member has reviewed the code and is able to explain it.

The report text was written entirely by the group members.

## References

- Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, R. Heart Disease. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/45/heart+disease
- Sony, R. UCI Heart Disease Data. Kaggle. https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
- scikit-learn: https://scikit-learn.org
- XGBoost: https://xgboost.readthedocs.io
- pandas, NumPy, Matplotlib, Seaborn
