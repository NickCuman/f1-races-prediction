from xgboost import XGBClassifier


def new_model():
    return XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.06,
        reg_lambda=5.0,
        min_child_weight=5,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=2,
        random_state=42
    )
