# Heart Disease Prediction: Decision Trees vs. Random Forests

A machine learning classification project exploring decision trees, pruning, hyperparameter tuning, and ensemble learning to predict heart disease from clinical data.

The project focuses not only on model performance, but also on overfitting, data leakage, evaluation methodology, and the limitations of small medical datasets.

## Project Overview

The objective is to compare tree-based classification approaches and evaluate their ability to generalize to unseen data.

Models and techniques explored:
- Decision Tree Classifier
- Depth-controlled and pruned Decision Trees
- GridSearchCV-based hyperparameter tuning
- Random Forest Classifier
- Cross-validation and nested cross-validation
- Classification metrics and ROC-AUC
- Impurity-based and permutation feature importance

## Dataset

**Source:** [Heart Disease Dataset – Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)

The dataset contains demographic and clinical measurements used to predict a binary heart disease diagnosis label.

| Property | Description |
|---|---|
| Raw records | 1,025 |
| Features | 13 predictive attributes |
| Target | `target` |
| Unique records after cleaning | 302 |
| Missing values | None reported in the notebook |

### Features

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type |
| `trestbps` | Resting blood pressure |
| `chol` | Serum cholesterol |
| `fbs` | Fasting blood sugar above 120 mg/dl |
| `restecg` | Resting ECG result |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment |
| `ca` | Number of major vessels colored by fluoroscopy |
| `thal` | Thalassemia result |

Several attributes are categorical codes rather than continuous numerical measurements.

## Workflow

### 1. Data Cleaning
- Inspect dataset structure and missing values.
- Identify and remove exact duplicate records.
- Perform duplicate removal before splitting to reduce the risk of identical observations appearing in both training and test sets.

### 2. Exploratory Data Analysis
- Examine feature distributions and class counts.
- Explore relationships between clinical attributes and the target.
- Analyze correlations and grouped statistics.

### 3. Model Development
- Train an unrestricted Decision Tree.
- Study overfitting using training and test performance.
- Evaluate depth-controlled trees using cross-validation.
- Tune tree hyperparameters using GridSearchCV.
- Train a Random Forest as an ensemble alternative.

### 4. Model Evaluation
- Use a stratified train/test split shared across models.
- Compare held-out test accuracy and training-set cross-validation results.
- Evaluate precision, recall, F1-score, confusion matrix, and ROC-AUC.
- Use nested cross-validation to estimate tuned-model generalization while accounting for hyperparameter selection.

### 5. Feature Importance
- Analyze Random Forest impurity-based feature importance.
- Cross-check findings using permutation importance on the test set.
- Interpret importance as model reliance, not evidence of clinical causation.

## Model Results

### Held-Out Test Performance

| Model | Test Accuracy |
|---|---:|
| Full Decision Tree | 80.3% |
| Depth-Controlled Tree (Depth = 8) | 78.7% |
| Tuned Decision Tree | 72.1% |
| Random Forest | 75.4% |

### Cross-Validation Results

| Model | CV Mean Accuracy | CV Standard Deviation |
|---|---:|---:|
| Full Decision Tree | 78.0% | 2.8% |
| Depth-Controlled Tree (Depth = 8) | 78.4% | 3.6% |
| Random Forest | 84.6% | 4.3% |

**Nested CV – Tuned Decision Tree:** 78.8% ± 2.0%

The Random Forest achieved the strongest mean cross-validation accuracy among the fixed models. The unrestricted Decision Tree achieved the highest accuracy on the single held-out test split, while also fitting the training data perfectly.

These results illustrate why a single train/test split may not be sufficient to determine which model generalizes best.

## Key Findings

- An unrestricted Decision Tree can fit training data perfectly while performing less strongly on unseen observations.
- Controlling tree depth can reduce complexity, though it does not guarantee better test accuracy.
- Hyperparameter tuning and model selection require careful evaluation to avoid optimistic performance estimates.
- Random Forest showed stronger cross-validation performance than the individual tree models in this experiment.
- Nested cross-validation provides a more appropriate estimate of tuned-model generalization than the tuning score alone.
- Feature importance identifies patterns used by the model but does not establish medical causation.

## Limitations

- The dataset reduces to only 302 unique records after duplicate removal.
- A small held-out test set makes accuracy sensitive to individual observations.
- Cross-validation scores also have uncertainty and should not be treated as definitive evidence of model superiority.
- The dataset is a single public source and may not represent broader patient populations.
- The notebook does not establish clinical validity or suitability for real-world diagnosis.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook

## Repository Contents

- `heart-disease-prediction.ipynb` — data cleaning, EDA, model training, evaluation, feature importance, and conclusions.

## Running the Notebook

Clone the repository:

```bash
git clone https://github.com/Kriti0613/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Open the notebook in Jupyter and ensure the Kaggle dataset is available at the path used in the notebook, or update the data-loading cell to point to your local `heart.csv` file.

## Disclaimer

This project is intended for educational and machine learning experimentation purposes only. It is not a clinically validated diagnostic system and should not be used for medical decision-making.

## Author

**Kriti**

[GitHub Profile](https://github.com/Kriti0613)
