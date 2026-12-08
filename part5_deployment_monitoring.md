# Deployment and Monitoring Note

## 1. Which model would be deployed
We would deploy the **tuned XGBoost pipeline** from Section 3 of the notebook (test ROC-AUC 0.913, recall 0.89). It is saved as one scikit-learn `Pipeline` (preprocessor → model), so imputation, scaling, encoding and the `hr_pct` feature step are applied in exactly the same way to new patients as during training. The regularized Logistic Regression (test ROC-AUC 0.901) is a good fallback if doctors need a simpler, more explainable model.

## 2. How the model would be served
- **Saving:** the fitted pipeline is saved with `joblib.dump(best_model, "heart_model_v1.joblib")`, together with the library versions from `environment.yml` and the training date.
- **Serving:** a small web API (for example FastAPI or Flask) loads the saved pipeline once at start-up. A hospital system sends one patient's clinical values (age, sex, cp, trestbps, chol, fbs, restecg, thalch, exang, oldpeak, slope, thal) as JSON, and the API returns the **probability of heart disease** and a flag (high / low risk).
- **Input checks:** the API rejects or flags impossible values (for example cholesterol or blood pressure of 0, age outside 20–100) and unknown categories before predicting.
- **Decision threshold:** because a missed patient costs more than a false alarm, the threshold can be set below 0.5 to raise recall, after agreeing on it with clinicians.
- **Use:** the output is shown to a doctor as decision support only. It never makes a diagnosis on its own.

## 3. How the model would be monitored
- **Data drift:** every month, compare the distribution of incoming features (age, sex ratio, chol, oldpeak, cp, missing-value rates) with the training data, for example with a KS test or population stability index. A large shift (for example a new hospital or a different patient mix) is a warning sign.
- **Prediction drift:** track the share of patients flagged as high risk. A sudden rise or drop without a clinical reason suggests a data problem.
- **Performance:** when confirmed diagnoses become available, recompute recall, precision, F1 and ROC-AUC on the new patients. Recall is the most important metric to watch.
- **Fairness:** report the same metrics separately for men and women, because our test set showed a much higher false positive rate for healthy men (38%) than for healthy women (about 4%).
- **Logging:** every request is logged with the model version, inputs (anonymised) and output, so errors can be traced.

## 4. Retraining and versioning
- Retrain when recall or ROC-AUC drops clearly below the test results (for example ROC-AUC below 0.85), when strong drift is found, or on a fixed schedule (for example every 6–12 months).
- Each new model is trained with the same pipeline, compared with the current model on a fresh held-out set, and only replaces it if it is at least as good overall **and** for each sex.
- Models are versioned (v1, v2, …) so the previous version can be restored quickly if a new one performs worse.

## 5. Limitations for deployment
The model was trained on only 920 patients from four hospitals collected decades ago, with many imputed values in `thal` and `slope`. Before any real use it would need validation on recent, local patient data and approval from clinicians. It is a student project and must not be used to diagnose patients.
