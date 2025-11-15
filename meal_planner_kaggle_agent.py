"""
Meal Planner Kaggle Competition – Concierge Agent
-------------------------------------------------
This template is designed for any Kaggle competition related to meal planning, 
meal recommendation, nutrition prediction, or recipe ranking.

It includes:
✔ Data loading
✔ Preprocessing
✔ Feature engineering
✔ Model training (LightGBM)
✔ Submission creation

Update CONFIG with the actual competition name + file columns.
"""

import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, roc_auc_score

# ---------------- CONFIG -----------------
CONFIG = {
    "competition": "meal-planner-competition",   # Kaggle slug
    "train_file": "train.csv",
    "test_file": "test.csv",
    "submission_file": "sample_submission.csv",
    "target": "rating",        # Example target: meal rating
    "id_col": "id",
    "n_splits": 5,
    "model_out": "models",
    "random_state": 42,
}

os.makedirs(CONFIG["model_out"], exist_ok=True)

# ------------- AGENTS --------------------

class DataAgent:
    def __init__(self, dir="data"):
        self.dir = dir

    def load(self):
        train = pd.read_csv(os.path.join(self.dir, CONFIG["train_file"]))
        test = pd.read_csv(os.path.join(self.dir, CONFIG["test_file"]))
        sub = pd.read_csv(os.path.join(self.dir, CONFIG["submission_file"]))
        return train, test, sub

class PreprocessAgent:
    def __init__(self):
        self.encoders = {}

    def fill(self, df):
        for col in df.columns:
            if df[col].dtype == "object": df[col] = df[col].fillna("NA")
            else: df[col] = df[col].fillna(df[col].median())
        return df

    def encode(self, train, test):
        cat_cols = train.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            le = LabelEncoder()
            le.fit(pd.concat([train[col], test[col]]).astype(str))
            train[col] = le.transform(train[col].astype(str))
            test[col] = le.transform(test[col].astype(str))
            self.encoders[col] = le
        return train, test

class FeatureAgent:
    def engineer(self, df):
        # Example: recipe length, calorie-density, text length
        if "ingredients" in df.columns:
            df["ingredients_len"] = df["ingredients"].astype(str).apply(lambda x: len(x.split(",")))
        if "meal" in df.columns:
            df["meal_text_len"] = df["meal"].astype(str).apply(len)
        return df

class ModelAgent:
    def train_cv(self, X, y, X_test):
        params = {
            "objective": "regression",
            "metric": "rmse",
            "verbosity": -1,
        }

        folds = KFold(n_splits=CONFIG["n_splits"], shuffle=True, random_state=42)
        preds = np.zeros(len(X_test))
        oof = np.zeros(len(X))

        for fold, (tr, val) in enumerate(folds.split(X, y)):
            X_tr, X_val = X.iloc[tr], X.iloc[val]
            y_tr, y_val = y.iloc[tr], y.iloc[val]

            train_set = lgb.Dataset(X_tr, label=y_tr)
            val_set = lgb.Dataset(X_val, label=y_val)

            model = lgb.train(
                params,
                train_set,
                valid_sets=[train_set, val_set],
                num_boost_round=5000,
                early_stopping_rounds=200,
                verbose_eval=False
            )

            oof[val] = model.predict(X_val)
            preds += model.predict(X_test) / CONFIG["n_splits"]

            model.save_model(f"models/model_fold{fold}.txt")

        score = np.sqrt(mean_squared_error(y, oof))
        print("CV RMSE:", score)
        return preds

class SubmissionAgent:
    def create(self, test_df, preds):
        sub = pd.DataFrame({
            CONFIG["id_col"]: test_df[CONFIG["id_col"]],
            CONFIG["target"]: preds
        })
        sub.to_csv("submission.csv", index=False)
        print("Saved submission.csv")

# --------------- PIPELINE ------------------

def run():
    data = DataAgent()
    train, test, sub = data.load()

    prep = PreprocessAgent()
    train = prep.fill(train)
    test = prep.fill(test)
    train, test = prep.encode(train, test)

    feat = FeatureAgent()
    train = feat.engineer(train)
    test = feat.engineer(test)

    features = [c for c in train.columns if c not in [CONFIG["target"], CONFIG["id_col"]]]

    X = train[features]
    y = train[CONFIG["target"]]
    X_test = test[features]

    model = ModelAgent()
    preds = model.train_cv(X, y, X_test)

    sub_agent = SubmissionAgent()
    sub_agent.create(test, preds)


if __name__ == "__main__":
    run()
