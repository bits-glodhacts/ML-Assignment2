
# ==========================================================
# BITS Pilani - M.Tech AIML
# Machine Learning Assignment 2
# Data Preprocessing
# ==========================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42
TARGET_COLUMN = "income"


def load_dataset(file_path):

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    print("Original dataset shape:", df.shape)

    return df


def clean_dataset(df):

    df = df.copy()

    # Remove leading and trailing spaces
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()

    # Standardize target labels
    df[TARGET_COLUMN] = df[TARGET_COLUMN].str.rstrip(".")

    # Remove duplicate records
    duplicate_count = df.duplicated().sum()

    print("Duplicate records:", duplicate_count)

    df = df.drop_duplicates().reset_index(drop=True)

    print("Shape after duplicate removal:", df.shape)

    return df


def prepare_data(df):

    # Separate features and target
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing pipelines
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])

    # Stratified 80:20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data without fitting
    X_test_processed = preprocessor.transform(X_test)

    print("\nPreprocessing completed successfully!")

    print("Training data shape:", X_train_processed.shape)
    print("Testing data shape:", X_test_processed.shape)

    print("\nTraining class distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting class distribution:")
    print(y_test.value_counts(normalize=True))

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor
    )


if __name__ == "__main__":

    df = load_dataset("/content/test_data.csv")

    print("\nMissing values before preprocessing:")
    print(df.isnull().sum())

    df = clean_dataset(df)

    results = prepare_data(df)

    print("\nData preprocessing module executed successfully!")
