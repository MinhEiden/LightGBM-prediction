import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from LightGBM.preprocessing import prepare_data
from LightGBM.model import train_model, predict, save_model
from LightGBM.metrics import calculate_metrics, print_metrics, print_feature_importance


def main():
    print("=" * 60)
    print("  LIGHTGBM - DỰ ĐOÁN SỐ ĐƠN HÀNG THÀNH CÔNG NGÀY T")
    print("=" * 60)

    # 1. Chuẩn bị dữ liệu
    print("\n[1/4] Đang chuẩn bị dữ liệu...")
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = prepare_data()

    # 2. Train model
    print("\n[2/4] Đang train model LightGBM...")
    model = train_model(X_train, y_train, X_val, y_val)

    # 3. Đánh giá trên tập Validation
    print("\n[3/4] Đánh giá model...")
    y_val_pred = predict(model, X_val)
    val_metrics = calculate_metrics(y_val, y_val_pred)
    print_metrics(val_metrics, dataset_name='Validation')

    # 4. Đánh giá trên tập Test
    y_test_pred = predict(model, X_test)
    test_metrics = calculate_metrics(y_test, y_test_pred)
    print_metrics(test_metrics, dataset_name='Test')

    # 5. Feature Importance
    print_feature_importance(model, feature_cols, top_n=10)

    # 6. Lưu model
    save_model(model)

    print("\n[4/4] Hoàn tất!")


if __name__ == '__main__':
    main()
