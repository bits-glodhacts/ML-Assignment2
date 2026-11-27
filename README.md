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

## 6. Model Evaluation Results

All five classification models were evaluated on the same test dataset using six performance metrics.

| Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 85.20% | 0.9081 | 73.04% | 60.53% | 66.20% | 0.5724 |
| Decision Tree | 82.14% | 0.7587 | 62.42% | 63.78% | 63.10% | 0.5132 |
| KNN | 83.89% | 0.8667 | 68.35% | 60.92% | 64.42% | 0.5420 |
| Gaussian Naive Bayes | 59.90% | 0.8174 | 36.72% | 93.36% | 52.71% | 0.3736 |
| Random Forest | 85.58% | 0.9050 | 72.89% | 63.31% | 67.77% | 0.5878 |

## 7. Performance Visualization

The following graph compares all five models across Accuracy, AUC, Precision, Recall, F1 Score and MCC.

![Performance comparison of five classification models](model_comparison.png)

The detailed numerical results are available in [model_comparison.csv](model_comparison.csv).

## 8. Observations on Model Performance

- **Logistic Regression:** Achieved the highest AUC (0.9081) and Precision (73.04%), indicating strong ranking performance and a relatively high proportion of correct positive predictions.
- **Decision Tree:** Achieved 82.14% accuracy. Its AUC of 0.7587 was the lowest among the five models.
- **KNN:** Achieved 83.89% accuracy and an AUC of 0.8667, providing a reasonable classification result.
- **Gaussian Naive Bayes:** Achieved the highest Recall (93.36%) but had lower Precision (36.72%) and Accuracy (59.90%). It identified most positive cases but also produced more false-positive predictions.
- **Random Forest:** Achieved the highest Accuracy (85.58%), F1 Score (67.77%) and MCC (0.5878), showing the strongest overall balance among the evaluated models.

### Overall Winner

**Random Forest** is selected as the best overall model for this experiment because it achieved the highest Accuracy, F1 Score and MCC. However, Logistic Regression achieved slightly higher AUC and Precision. Therefore, the most suitable model can depend on the evaluation metric and application requirements.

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

This assignment implemented and evaluated five classification algorithms using the Adult Census Income dataset from the UCI Machine Learning Repository.

The dataset was cleaned and preprocessed using missing-value imputation, duplicate removal, categorical encoding and numerical feature scaling. An 80:20 stratified train-test split was used, with preprocessing transformations fitted only on the training data.

The models were compared using Accuracy, AUC, Precision, Recall, F1 Score and Matthews Correlation Coefficient. Based on the experimental results, Random Forest provided the strongest overall performance, while Logistic Regression achieved the highest AUC and Precision.

The experiment demonstrates that different classification algorithms perform differently depending on the evaluation metric.

**Academic Programme:** M.Tech Artificial Intelligence and Machine Learning

**Institute:** BITS Pilani – Work Integrated Learning Programmes

**Course:** Machine Learning

**Assignment:** Assignment 2
