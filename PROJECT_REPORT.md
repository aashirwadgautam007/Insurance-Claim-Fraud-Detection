# Machine Learning Project Report

## Title
**Insurance Claim Fraud Detection Using Machine Learning**

## Abstract
Insurance claim fraud can increase operational costs and affect the reliability of claim-processing systems. Reviewing every claim manually can be time-consuming, so machine-learning methods can be explored as tools for prioritising claims for further investigation. This project develops an educational classification system that estimates whether a motor-insurance claim belongs to a fraud-labelled category. It uses a synthetic dataset, performs data preprocessing, compares Logistic Regression and Random Forest, evaluates the selected model with imbalance-aware metrics, and provides a Streamlit interface for demonstration. The output is a risk score intended to support human review; it is not proof of fraud.

## 1. Introduction
An insurance claim is a request made by a policyholder to receive benefits under an insurance policy. Most claims are genuine, but some may contain false, exaggerated, or misleading information. Manual investigation of every claim may require considerable time and resources. A machine-learning model can learn patterns from previously labelled examples and estimate which new records are more similar to the positive class. The model can therefore help organise a review queue, provided that its predictions are checked by trained staff.

## 2. Problem Statement
The objective is to build a binary classification model that uses claim-related information—such as claim amount, reporting delay, accident details, previous claims, and policy information—to estimate whether a claim should be flagged for additional investigation.

## 3. Objectives
- Understand the machine-learning approach to insurance-claim fraud screening.
- Prepare numerical and categorical claim attributes for model training.
- Handle class imbalance using class-weighted algorithms and suitable evaluation metrics.
- Compare Logistic Regression with Random Forest.
- Evaluate performance on data not used for model selection.
- Build a simple interface for entering claim details and displaying a score.

## 4. Scope and Assumptions
This version focuses on motor-insurance claims and uses a synthetic dataset generated for learning. Its distributions and labels are simulated and must not be interpreted as real-world insurance statistics. The model does not establish intent, investigate evidence, or decide whether a claim is legally fraudulent.

## 5. Dataset Description
The CSV contains 6,000 generated claim records. Example features include customer age, policy type, vehicle age, accident severity, incident hour, claim amount, annual premium, delay in reporting, police-report status, witness status, previous-claim count, customer tenure, recent address change, vehicle ownership, and claim channel. The target column is `fraud_reported`, where 1 represents a fraud-labelled synthetic record and 0 represents a non-fraud-labelled synthetic record. `claim_id` is retained for reference but removed before training.

## 6. Tools and Technologies
- **Python:** Main programming language.
- **Pandas and NumPy:** Data handling and numerical operations.
- **Scikit-learn:** Preprocessing, classification, splitting, and evaluation.
- **Joblib:** Saving and loading the fitted model pipeline.
- **Matplotlib:** Confusion-matrix visualisation.
- **Streamlit:** Browser-based demonstration interface.

## 7. Methodology

### 7.1 Data preparation
The target column is separated from the input features. The claim identifier is excluded because it is not a meaningful claim characteristic. The dataset is split using stratification into training, validation, and test subsets. The test subset remains separate until the final evaluation.

### 7.2 Preprocessing
Numerical columns are imputed with their median and standardised. Categorical columns are imputed with their most frequent value and converted into numerical indicator columns using one-hot encoding. The preprocessing steps are placed inside a scikit-learn pipeline so that the same transformations are applied during training and prediction.

### 7.3 Algorithms

**Logistic Regression:** A classification algorithm that estimates the probability of a positive class using a logistic function. It provides a useful baseline and is relatively straightforward to interpret. Class weighting is used to give additional importance to the minority class.

**Random Forest:** An ensemble algorithm that trains multiple decision trees on varied samples and feature subsets. The trees' predictions are combined to produce a class probability. Class weighting is used to reduce the effect of class imbalance.

### 7.4 Model selection and threshold
The algorithms are compared using average precision on the validation subset. The model with the higher validation average precision is selected. A decision threshold is chosen using validation precision and recall to maximise the F1 score. The selected pipeline is then refitted using training plus validation data. The held-out test subset is used for the final evaluation only.

## 8. System Architecture

```text
Claim CSV / User Input
          |
          v
     Data Validation
          |
          v
  Preprocessing Pipeline
  (Imputation + Scaling + One-Hot Encoding)
          |
          v
  Classification Model
  (Logistic Regression / Random Forest)
          |
          v
  Fraud-Risk Probability
          |
          v
  Threshold-Based Review Flag
          |
          v
 Human Investigation and Final Decision
```

## 9. Evaluation
The project reports precision, recall, F1 score, ROC-AUC, average precision, accuracy, balanced accuracy, and a confusion matrix. Precision is important because false alerts consume investigation resources. Recall is important because missed fraud-labelled cases may remain undetected. F1 provides a balance between precision and recall. ROC-AUC and average precision evaluate ranking performance across thresholds.

### Demonstration results
With the included 6,000-row synthetic dataset and the fixed random seed, the training script selected Logistic Regression. The decision threshold selected on validation data was approximately 0.6294. On the held-out test split, the bundled run produced:

| Metric | Test result |
|---|---:|
| Accuracy | 0.8192 |
| Balanced accuracy | 0.6783 |
| Precision | 0.3302 |
| Recall | 0.4931 |
| F1 score | 0.3955 |
| ROC-AUC | 0.7666 |
| Average precision | 0.3910 |

Confusion matrix (actual rows × predicted columns): `[[912, 144], [73, 71]]`. These values are only a reproducible demonstration on simulated data. They do not estimate performance on real insurance claims. All generated results are saved under the `reports/` folder.

## 10. Application
The Streamlit application accepts a set of claim attributes through a form. It passes the entered values to the saved preprocessing-and-model pipeline, calculates the positive-class probability, and compares that probability with the selected threshold. It displays the score and whether the claim is below or above the review threshold.

## 11. Limitations
- The dataset is simulated and cannot establish real-world predictive performance.
- Real claims may contain missing, inconsistent, delayed, or manipulated information.
- Fraud patterns can change over time, so a deployed model would require monitoring and retraining.
- The model may produce false positives and false negatives.
- A score does not explain the full circumstances of a claim and is not proof of wrongdoing.
- Real deployment requires privacy safeguards, fairness testing, explainability, legal review, and human oversight.

## 12. Future Enhancements
- Evaluate the model on a verified, representative, and lawfully obtained real-world dataset.
- Add explainability methods such as SHAP or permutation importance.
- Calibrate predicted probabilities and study decision thresholds with domain experts.
- Add data-drift monitoring and periodic retraining.
- Integrate secure role-based access, audit logs, and human feedback from investigators.

## 13. Conclusion
This project demonstrates an end-to-end machine-learning workflow for insurance claim fraud screening. It covers synthetic data generation, preprocessing of mixed data types, comparison of two classification algorithms, threshold selection, test-set evaluation, model persistence, and a simple web interface. It illustrates how machine learning can assist in prioritising claims for human review while emphasising that a prediction is not proof of fraud and should not replace a fair investigation.

## 14. References
1. Scikit-learn documentation: https://scikit-learn.org/stable/
2. Pandas documentation: https://pandas.pydata.org/docs/
3. Streamlit documentation: https://docs.streamlit.io/
4. NumPy documentation: https://numpy.org/doc/
