# Machine Learning Classification – BITS Pilani M.Tech AIML

## 1. Problem Statement

The objective of this assignment is to implement and evaluate multiple machine learning classification algorithms using a common dataset.

The project aims to predict whether an individual's annual income exceeds $50,000 based on demographic and employment-related information.

Five classification algorithms are implemented and compared using standard evaluation metrics.

## 2. Dataset Description

**Dataset Name:** Adult Census Income Dataset

**Dataset Source:** UCI Machine Learning Repository

**Dataset Link:** https://archive.ics.uci.edu/dataset/2/adult

**Problem Type:** Binary Classification

**Target Variable:** income

**Target Classes:**
- `<=50K` – Income less than or equal to $50,000.
- `>50K` – Income greater than $50,000.

**Dataset Information:**
- Number of instances: 48,842 (original dataset)
- Number of input features: 14
- Feature types: Numerical and categorical
- Missing values: Present
- Class distribution: To be examined during data analysis.

The dataset was selected because it meets the assignment requirements and provides an opportunity to implement different classification techniques.

## 3. GitHub Repository Link

**Repository:** https://github.com/bits-glodhacts/ML-Assignment2

The repository contains the Python source code, dataset, dependency file, and documentation required to execute the project.

## 4. Data Preprocessing

The following preprocessing operations are performed:

1. Loading the dataset.
2. Identifying and handling missing values.
3. Identifying and removing duplicate records.
4. Encoding categorical variables.
5. Applying feature scaling wherever required.
6. Splitting the dataset into training and testing sets using an 80:20 ratio.
7. Maintaining class distribution using stratified sampling.
8. Using a fixed random seed for reproducibility.
9. Fitting preprocessing transformations only on training data to prevent data leakage.

## 5. Machine Learning Models Used

The following five classification algorithms are implemented using the same dataset:

### 5.1 Logistic Regression
A supervised classification algorithm used to estimate the probability of an observation belonging to a particular class.

### 5.2 Decision Tree Classifier
A tree-based algorithm that makes predictions using a sequence of feature-based decisions.

### 5.3 K-Nearest Neighbors (KNN)
A classification algorithm that predicts the class of a new observation based on its nearest neighbors.

### 5.4 Naive Bayes Classifier
A probabilistic classification algorithm based on Bayes' theorem and the assumption of conditional independence between features.

### 5.5 Random Forest Classifier (Ensemble)
An ensemble learning algorithm that combines multiple decision trees to improve classification performance.

## 6. Model Evaluation Metrics

Each model is evaluated using the following six metrics:

1. Accuracy
2. AUC Score
3. Precision
4. Recall
5. F1 Score
6. Matthews Correlation Coefficient (MCC)

### 6.1 Model Comparison Table

The actual evaluation results will be updated after executing all five models.

| ML Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | TBD | TBD | TBD | TBD | TBD | TBD |
| Decision Tree | TBD | TBD | TBD | TBD | TBD | TBD |
| KNN | TBD | TBD | TBD | TBD | TBD | TBD |
| Naive Bayes | TBD | TBD | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD | TBD | TBD |

## 7. Performance Visualization

The performance of all five classification models will be represented graphically.

The following visualizations will be included:

- Accuracy comparison.
- AUC comparison.
- Precision comparison.
- Recall comparison.
- F1-score comparison.
- MCC comparison.

These visualizations will help compare the performance of different classification algorithms.

## 8. Observations on Model Performance

The observations will be updated based on the actual experimental results.

| ML Model | Observation |
|---|---|
| Logistic Regression | To be updated after evaluation. |
| Decision Tree | To be updated after evaluation. |
| KNN | To be updated after evaluation. |
| Naive Bayes | To be updated after evaluation. |
| Random Forest | To be updated after evaluation. |

### Overall Winner

The best-performing model will be identified after comparing all six evaluation metrics.

**Selected Model:** To be updated after experimentation.

## 9. Project Structure

```text
ML-Assignment2/
│
├── README.md
├── requirements.txt
├── test_data.csv
│
└── model/
    ├── data_preprocessing.py
    ├── logistic_regression.py
    ├── decision_tree.py
    ├── knn.py
    ├── naive_bayes.py
    ├── random_forest.py
    └── model_evaluation.py
```

## 10. Requirements

The project uses Python and the following libraries:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- ucimlrepo
- joblib

All dependencies are listed in `requirements.txt`.

## 11. Execution Instructions

### Step 1: Clone the repository

```bash
git clone https://github.com/bits-glodhacts/ML-Assignment2.git
```

### Step 2: Navigate to the project directory

```bash
cd ML-Assignment2
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Execute the Python program

Run the project files in the required order, starting with data preprocessing, followed by model training and evaluation.

### Step 5: Review the results

Compare the evaluation metrics and generated visualizations to identify the best-performing classification model.

## 12. Conclusion

This project implements five machine learning classification algorithms using the Adult Census Income dataset.

The models are evaluated using six performance metrics to understand their classification effectiveness.

The experimental results will be used to identify the most suitable classification algorithm for the selected dataset.

---

**Academic Programme:** M.Tech Artificial Intelligence and Machine Learning

**Institute:** BITS Pilani – Work Integrated Learning Programmes

**Course:** Machine Learning

**Assignment:** Assignment 2
