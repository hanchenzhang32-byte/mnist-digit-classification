from sklearn.linear_model import LogisticRegression
import sklearn.metrics as metrics
import pandas as pd
import numpy as np


def identify_customers(data_train, data_test):
    # 1. Data cleaning: drop rows with at least one "NULL" value
    data_train = data_train.replace("NULL", np.nan).dropna()

    # 3. Target extraction: yes -> 1, no -> 0
    target_train = (data_train["has_subscribed"] == "yes").astype(int)

    # 2. One-hot encoding (numeric columns that came in as text become numbers;
    #    columns that are already numeric keep the dtype pandas gave them)
    features_train = data_train.drop(columns="has_subscribed")
    num_cols = data_test.select_dtypes("number").columns
    features_train[num_cols] = features_train[num_cols].apply(pd.to_numeric)
    onehot_train = pd.get_dummies(features_train, dtype=int)
    onehot_test = pd.get_dummies(data_test, dtype=int)[onehot_train.columns]

    # 4. Model training (balanced class weights: only ~11% of clients subscribed)
    model = LogisticRegression(solver="liblinear", class_weight="balanced")
    model.fit(onehot_train, target_train)

    # 5. Predictions on the test set (ndarray of 1/0)
    predictions_test = model.predict(onehot_test)

    # 6-7. Recall and ROC AUC on the training set
    recall = metrics.recall_score(target_train, model.predict(onehot_train))
    roc_auc = metrics.roc_auc_score(target_train, model.predict_proba(onehot_train)[:, 1])

    return {
        "onehot_train": onehot_train,
        "target_train": target_train,
        "onehot_test": onehot_test,
        "model": model,
        "predictions_test": predictions_test,
        "recall": recall,
        "roc_auc": roc_auc,
    }
