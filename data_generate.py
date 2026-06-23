import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

NUM_DAYS = 730
START_DATE = datetime(2024, 1, 1)
DISTRIBUTORS = ['NPP_01', 'NPP_02', 'NPP_03', 'NPP_04', 'NPP_05']
CUSTOMERS_PER_DIST = 20

np.random.seed(42)

customers = []
for dist in DISTRIBUTORS:
    for i in range(1, CUSTOMERS_PER_DIST + 1):
        customers.append({'distributor_id': dist, 'customer_id': f'{dist}_CUS_{i:02d}'})

data = []
for cust in customers:
    is_vip = np.random.rand() < 0.3
    base_prob = np.random.uniform(0.5, 0.8) if is_vip else np.random.uniform(0.2, 0.45)

    typical_qty = np.random.randint(15, 25) if is_vip else np.random.randint(5, 12)
    typical_price = np.random.randint(400000, 700000) if is_vip else np.random.randint(150000, 350000)

    for day in range(NUM_DAYS):
        current_date = START_DATE + timedelta(days=day)
        day_of_week = current_date.weekday()
        month = current_date.month

        # Seasonality theo ngày trong tuần (pattern cực mạnh)
        daily_modifier = 1.0
        if day_of_week == 0:
            daily_modifier = 2.0
        elif day_of_week == 4:
            daily_modifier = 1.6
        elif day_of_week == 3:
            daily_modifier = 1.2
        elif day_of_week == 5:
            daily_modifier = 0.15
        elif day_of_week == 6:
            daily_modifier = 0.1

        # Seasonality theo tháng
        if month in [11, 12, 1]:
            daily_modifier *= 1.4
        elif month in [6, 7, 8]:
            daily_modifier *= 0.75

        final_prob = min(base_prob * daily_modifier, 0.95)
        is_buying = np.random.rand() < final_prob

        if is_buying:
            noise = np.random.uniform(0.95, 1.05)
            qty_modifier = 1.0
            if day_of_week == 0:
                qty_modifier = 1.15
            elif day_of_week == 4:
                qty_modifier = 1.08
            elif day_of_week >= 5:
                qty_modifier = 0.8

            orders_today = max(1, int(typical_qty * noise * qty_modifier))
            revenue_today = orders_today * int(typical_price * np.random.uniform(0.95, 1.05))
        else:
            orders_today = 0
            revenue_today = 0

        data.append({
            'distributor_id': cust['distributor_id'],
            'customer_id': cust['customer_id'],
            'timestamp': current_date,
            'day_of_week': current_date.strftime('%A'),
            'month': month,
            'is_weekend': 1 if day_of_week >= 5 else 0,
            'orders_today': orders_today,
            'revenue_today': revenue_today
        })

df = pd.DataFrame(data)
df = df.sort_values(by=['customer_id', 'timestamp']).reset_index(drop=True)

df['target_orders'] = df['orders_today']

for i in range(1, 8):
    df[f'orders_T_{i}'] = df.groupby('customer_id')['target_orders'].shift(i)
    df[f'rev_T_{i}'] = df.groupby('customer_id')['revenue_today'].shift(i)

df['total_orders_7d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).sum())
df['total_orders_30d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(30, min_periods=1).sum())
df['avg_orders_7d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
df['avg_orders_30d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(30, min_periods=1).mean())

df['avg_rev_7d'] = df.groupby('customer_id')['revenue_today'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
df['avg_rev_30d'] = df.groupby('customer_id')['revenue_today'].transform(lambda x: x.shift(1).rolling(30, min_periods=1).mean())
df['total_rev_7d'] = df.groupby('customer_id')['revenue_today'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).sum())

df['freq_7d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: (x.shift(1) > 0).rolling(7, min_periods=1).sum())
df['freq_30d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: (x.shift(1) > 0).rolling(30, min_periods=1).sum())

df['std_orders_7d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).std())
df['std_orders_30d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(30, min_periods=1).std())

df['orders_same_day_last_week'] = df.groupby('customer_id')['target_orders'].shift(7)
df['rev_same_day_last_week'] = df.groupby('customer_id')['revenue_today'].shift(7)

# Binary features: hôm qua / hôm kia... có mua hay không
for i in range(1, 8):
    df[f'bought_T_{i}'] = (df.groupby('customer_id')['target_orders'].shift(i) > 0).astype(int)

# Median và Max orders
df['median_orders_7d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).median())
df['median_orders_30d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(30, min_periods=1).median())
df['max_orders_7d'] = df.groupby('customer_id')['target_orders'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).max())

# Tỷ lệ mua trong 7 ngày gần nhất (buy_ratio)
df['buy_ratio_7d'] = df['freq_7d'] / 7
df['buy_ratio_30d'] = df['freq_30d'] / 30

def calculate_days_since_last(series):
    days_since = np.zeros(len(series))
    last_buy_idx = -1
    for i, val in enumerate(series):
        if i == 0:
            days_since[i] = 1
        else:
            if series.iloc[i-1] > 0:
                last_buy_idx = i - 1
            if last_buy_idx == -1:
                days_since[i] = i + 1
            else:
                days_since[i] = i - last_buy_idx
    return days_since

df['days_since_last_order'] = df.groupby('customer_id')['target_orders'].transform(calculate_days_since_last)

df = df.drop(columns=['orders_today', 'revenue_today'])
df = df.fillna(0)

os.makedirs('Data', exist_ok=True)
file_name = 'Data/lightgbm_feature_matrix.xlsx'
df.to_excel(file_name, index=False)
print(f"Đã tạo thành công file {file_name} với {len(df)} dòng dữ liệu!")