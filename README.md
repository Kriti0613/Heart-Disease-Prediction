# Heart Disease Prediction: Decision Trees vs. Random Forests

A beginner-friendly machine learning project that predicts the presence of heart disease from clinical measurements. It walks through data cleaning, exploratory analysis, decision trees, overfitting control, random forests, feature importance, and cross-validation.

> **Disclaimer:** This is a learning project built on a small, old dataset. It is not a medical tool and must not be used for diagnosis.

## Dataset

- **Source:** [Heart Disease Dataset on Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- **Size:** 1,025 rows and 14 columns as downloaded, but **723 rows are exact duplicates**, leaving **302 unique patients**.
- **Target:** `target` (1 = heart disease present, 0 = absent)
- **Features:** `age`, `sex`, `cp` (chest pain type), `trestbps` (resting blood pressure), `chol` (cholesterol), `fbs` (fasting blood sugar), `restecg`, `thalach` (max heart rate), `exang` (exercise-induced angina), `oldpeak`, `slope`, `ca`, `thal`

### Why duplicates matter

If duplicate rows are kept, identical patients can land in both the training and test sets (data leakage). This inflates accuracy and makes the model look better than it really is. All duplicates are removed **before** splitting the data.

## Project Workflow

1. **Data cleaning:** inspect the data, remove duplicates, check class balance and missing values
2. **Exploratory analysis:** age distribution by diagnosis, correlation heatmap, chest pain type vs. disease
3. **Decision tree:** train a baseline classifier and visualize the tree
4. **Overfitting analysis:** compare train vs. cross-validation accuracy across `max_depth` and choose a depth
5. **Random forest:** train an ensemble and compare it with the single tree
6. **Feature importance:** impurity-based and permutation importance
7. **Cross-validation:** stratified 5-fold comparison of all models

## Results

> Replace the values below with the numbers from your own run.

| Model | Test accuracy | 5-fold CV accuracy (mean ± std) |
|---|---|---|
| Decision tree (unpruned) |0.775  | ± 0.048 |
| Decision tree (max_depth = _fill in_) |0.768 | ± 0.061 |
| Random forest (200 trees) | 0.815  | ± 0.040 |

### Key takeaways

- _Unpruned tree: describe the gap between train and test accuracy._
- _Best depth and what happened to the train/validation curves beyond it._
- _Whether the random forest beat the pruned tree, and by how much relative to the standard deviation._
- _Top features by importance, and whether permutation importance agreed._

## Getting Started

### Requirements

- Python 3.9+
- pandas, numpy, matplotlib, seaborn, scikit-learn, jupyter

```bash
pip install -r requirements.txt
```

### Run

1. Download `heart.csv` from the Kaggle link above and place it in the `data/` folder.
2. Open the notebook:

```bash
jupyter notebook heart_disease_analysis.ipynb
```

## Repository Structure

```
.
├── heart.csv
├── heart_disease_analysis.ipynb
└── README.md
```

## Limitations

- Only about 300 unique patients, so test-set accuracy is noisy (one patient is roughly 1.6 percentage points on a 20% split).
- The data is an old, single-source collection and may not generalize to other populations.
- Feature importance shows what the model uses, not what causes disease.

## Possible Next Steps

- Tune the random forest (`max_depth`, `min_samples_leaf`, `max_features`)
- Add logistic regression and gradient boosting as baselines
- Report precision, recall, and ROC-AUC, not just accuracy
- Try a small PyTorch neural network and compare it with the tree-based models

## Author

Kriti Srivastava

## License

MIT (or your preferred license)
