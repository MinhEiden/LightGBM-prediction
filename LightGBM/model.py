import lightgbm as lgb
import numpy as np
import os
import joblib


def get_lgb_params():
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.02,
        'num_leaves': 127,
        'max_depth': 10,
        'min_child_samples': 5,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 3,
        'reg_alpha': 0.01,
        'reg_lambda': 0.01,
        'verbose': -1,
        'seed': 42,
        'n_jobs': -1,
    }
    return params


def train_model(X_train, y_train, X_val, y_val, params=None):
    if params is None:
        params = get_lgb_params()

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=2000,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=80),
            lgb.log_evaluation(period=100),
        ],
    )

    return model


def predict(model, X):
    y_pred = model.predict(X, num_iteration=model.best_iteration)
    y_pred = np.maximum(y_pred, 0)
    y_pred = np.round(y_pred).astype(int)
    return y_pred


def save_model(model, filepath='LightGBM/saved_model.joblib'):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model đã được lưu tại: {filepath}")


def load_model(filepath='LightGBM/saved_model.joblib'):
    model = joblib.load(filepath)
    print(f"Model đã được load từ: {filepath}")
    return model
