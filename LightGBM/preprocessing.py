import pandas as pd
import numpy as np


def load_data(filepath='Data/lightgbm_feature_matrix.xlsx'):
    df = pd.read_excel(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by=['customer_id', 'timestamp']).reset_index(drop=True)
    return df


def encode_features(df):
    day_mapping = {
        'Monday': 0, 'Tuesday': 1, 'Wednesday': 2,
        'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6
    }
    df['day_of_week_num'] = df['day_of_week'].map(day_mapping)
    df['distributor_encoded'] = df['distributor_id'].astype('category').cat.codes
    df['customer_encoded'] = df['customer_id'].astype('category').cat.codes
    return df


def select_features(df):
    feature_cols = [
        # Thời gian
        'day_of_week_num',
        'month',
        'is_weekend',

        # Định danh
        'distributor_encoded',
        'customer_encoded',

        # Lag features: số đơn T-1 đến T-7
        'orders_T_1', 'orders_T_2', 'orders_T_3', 'orders_T_4',
        'orders_T_5', 'orders_T_6', 'orders_T_7',

        # Lag features: doanh thu T-1 đến T-7
        'rev_T_1', 'rev_T_2', 'rev_T_3', 'rev_T_4',
        'rev_T_5', 'rev_T_6', 'rev_T_7',

        # Binary: hôm qua/kia... có mua không
        'bought_T_1', 'bought_T_2', 'bought_T_3', 'bought_T_4',
        'bought_T_5', 'bought_T_6', 'bought_T_7',

        # Rolling tổng/trung bình
        'total_orders_7d',
        'total_orders_30d',
        'avg_orders_7d',
        'avg_orders_30d',
        'avg_rev_7d',
        'avg_rev_30d',
        'total_rev_7d',

        # Tần suất & tỷ lệ mua
        'freq_7d',
        'freq_30d',
        'buy_ratio_7d',
        'buy_ratio_30d',

        # Độ biến động
        'std_orders_7d',
        'std_orders_30d',

        # Median & Max
        'median_orders_7d',
        'median_orders_30d',
        'max_orders_7d',

        # Cùng ngày tuần trước
        'orders_same_day_last_week',
        'rev_same_day_last_week',

        # Recency
        'days_since_last_order',
    ]

    target_col = 'target_orders'
    return feature_cols, target_col


def split_time_series(df, train_ratio=0.7, val_ratio=0.15):
    sorted_dates = sorted(df['timestamp'].unique())
    n_dates = len(sorted_dates)

    train_end_idx = int(n_dates * train_ratio)
    val_end_idx = int(n_dates * (train_ratio + val_ratio))

    train_end_date = sorted_dates[train_end_idx - 1]
    val_end_date = sorted_dates[val_end_idx - 1]

    df_train = df[df['timestamp'] <= train_end_date].copy()
    df_val = df[(df['timestamp'] > train_end_date) & (df['timestamp'] <= val_end_date)].copy()
    df_test = df[df['timestamp'] > val_end_date].copy()

    print(f"Train: {len(df_train)} dòng | {df_train['timestamp'].min().date()} -> {df_train['timestamp'].max().date()}")
    print(f"Val:   {len(df_val)} dòng | {df_val['timestamp'].min().date()} -> {df_val['timestamp'].max().date()}")
    print(f"Test:  {len(df_test)} dòng | {df_test['timestamp'].min().date()} -> {df_test['timestamp'].max().date()}")

    return df_train, df_val, df_test


def prepare_data(filepath='Data/lightgbm_feature_matrix.xlsx'):
    df = load_data(filepath)
    df = encode_features(df)
    feature_cols, target_col = select_features(df)
    df_train, df_val, df_test = split_time_series(df)

    X_train = df_train[feature_cols]
    y_train = df_train[target_col]
    X_val = df_val[feature_cols]
    y_val = df_val[target_col]
    X_test = df_test[feature_cols]
    y_test = df_test[target_col]

    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols
