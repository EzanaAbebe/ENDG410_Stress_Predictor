# ENDG410 Stress Predictor
Student Support Triage ClassificationA leak-free machine learning pipeline that predicts student support triage levels (Green, Amber, or Red) across 289,161 student records using academic, behavioral, demographic, financial, and psychological indicators.

This project compares Logistic Regression, Decision Tree, and Random Forest classifiers using stratified splits, 5-fold cross-validation, and per-class evaluation metrics to balance early at-risk student identification against advisor false-alarm fatigue.

## Project Overview
Early identification of struggling students allows academic advising teams to intervene before minor setbacks escalate:

- Green (51.9%): Low risk — routine monitoring.
- Amber (7.7%): Borderline risk — targeted advisor check-ins.
- Red (40.4%): High risk — immediate intervention.

Because the middle Amber band represents only 7.7% of the dataset and sits directly between Green and Red, evaluating models requires looking beyond overall accuracy to macro F1, per-class recall, and confusion matrices.

## Methodology & Leak-Free Pipeline
### 1. Data Leakage Prevention
To ensure predictions reflect genuine early indicators rather than post-outcome proxies, the following columns are excluded before splitting:
- Identifiers: student_id, source_dataset
- Target Proxies & Overlapping Outcomes: needs_help_band, needs_help_score, at_risk, final_score_pct, stress_level_3class

### 2. Train/Test Split & Cross-Validation
- Split: Stratified 80 / 20 train-test split (231,328 training rows, 57,833 unseen test rows).
- Validation: 5-fold cross-validation (cross_validate) on the training split tracking accuracy, macro F1, train-vs-validation gap, and fit time.
### 3. Model-Tailored Preprocessing (ColumnTransformer)
- Numeric Features: Median imputation (SimpleImputer(strategy="median")), plus StandardScaler and L2 Normalizer applied exclusively to Logistic Regression.
- Categorical Features: Most-frequent imputation (SimpleImputer(strategy="most_frequent")) followed by OneHotEncoder(handle_unknown="ignore") to avoid artificial ordinality.
### 4. Models Evaluated
- Logistic Regression: Regularized linear baseline (max_iter=1000) trained on standardized and L2-normalized features.
- Decision Tree: Non-linear single-tree model (max_depth=12) to capture feature interactions while preventing unchecked tree growth.
- Random Forest: Ensemble of 100 decision trees (max_depth=15) to reduce variance and improve stability.

## Results Summary (Unseen Test Set: 57,833 Records)
| Model | Test Accuracy | Green Recall | Amber Recall | Red Recall | False Red Alarms |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **92.7%** | **96.0%** | 81.3% | 90.7% | **1,391** |
| **Decision Tree** | 92.2% | 95.2% | **85.6%** | 89.6% | 1,631 |
| **Logistic Regression** | 91.4% | 94.7% | 71.9% | **91.0%** | 2,089 |

### Key Takeaways
- Strong Generalization: Cross-validation and unseen test scores align closely across all models (~91.4%–92.7%), confirming minimal overfitting.
- Best Overall Balance: Random Forest achieves the highest overall accuracy (92.7%) and reduces false Red alarms by ~33% compared to Logistic Regression (1,391 vs. 2,089), preserving advisor outreach capacity.
- Middle-Band Squeeze (Amber): All models perform strongly on Green and Red (>89% recall), while Amber exhibits lower recall—particularly for linear boundaries (71.9% in Logistic Regression)—due to natural feature overlap between neighboring bands.
## Repository Structure
├── compare_triage_models.py -> End-to-end preprocessing, 5-fold CV, evaluation & plotting script

├── final_student_dataset.csv -> Input dataset (289,161 student records)

├── triage_model_comparison_metrics.png -> CV vs. Test accuracy & per-class F1 bar charts

├── triage_model_comparison_confusion_matrices.png -> Side-by-side test set confusion matrices

├── triage_per_class_recall_comparison.png -> Per-class recall comparison across Green, Amber, and Red

├── LogisticRegression.ipynb

├── DecisionTree.ipynb

├── RandomForest.ipynb

└── README.md

## Quick Start
### Prerequisites
- Python 3.9+
- numpy, pandas, scikit-learn, matplotlib

### Installation & Execution
- pip install numpy pandas scikit-learn matplotlib
- python compare_triage_models.py

Running the script outputs the cross-validation and test summary tables to the console and saves all evaluation figures to the project directory.

## Ethical Considerations & Future Work
Human-in-the-Loop Decision Support: Triage bands are designed to assist academic advisors in prioritizing supportive outreach—never to automate disciplinary actions or academic penalties.Asymmetric Error Costs: Missing a high-risk (Red) or borderline (Amber) student risks delayed intervention, making subgroup fairness audits and recall monitoring essential before deployment.Future Improvements: Explore class_weight="balanced", probability threshold tuning, and gradient boosting classifiers to further improve Amber recall without inflating false Red alarms.
