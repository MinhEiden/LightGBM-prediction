import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)


def calculate_metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE: chỉ tính trên những dòng có target > 0 để tránh chia cho 0
    mask = y_true > 0
    if mask.sum() > 0:
        mape = mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100
    else:
        mape = float('nan')

    # Accuracy trong khoảng ±5 đơn (đếm % dự đoán sai lệch không quá 5 đơn)
    within_5 = np.mean(np.abs(y_true - y_pred) <= 5) * 100

    metrics = {
        'MAE': round(mae, 2),
        'RMSE': round(rmse, 2),
        'R2_Score': round(r2, 4),
        'MAPE (%)': round(mape, 2),
        'Accuracy ±5 đơn (%)': round(within_5, 2),
    }

    return metrics


def print_metrics(metrics, dataset_name='Test'):
    print(f"\n{'='*50}")
    print(f"  KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP {dataset_name.upper()}")
    print(f"{'='*50}")
    for name, value in metrics.items():
        print(f"  {name:<25}: {value}")
    print(f"{'='*50}\n")


def print_feature_importance(model, feature_cols, top_n=10):
    importance = model.feature_importance(importance_type='gain')
    feat_imp = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': importance,
    }).sort_values('Importance', ascending=False)

    print(f"\n{'='*50}")
    print(f"  TOP {top_n} FEATURE QUAN TRỌNG NHẤT")
    print(f"{'='*50}")
    for idx, row in feat_imp.head(top_n).iterrows():
        bar = '█' * int(row['Importance'] / feat_imp['Importance'].max() * 20)
        print(f"  {row['Feature']:<25} {bar} {row['Importance']:.0f}")
    print(f"{'='*50}\n")

    return feat_imp
