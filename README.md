# LightGBM Order Forecasting Model

Dự án này chứa mã nguồn để xây dựng, huấn luyện và đánh giá mô hình học máy (LightGBM) dự đoán số lượng đơn hàng thành công của ngày $T$ cho từng khách hàng dựa trên lịch sử mua hàng.

## Cấu trúc thư mục

- `data_generate.py`: Script dùng để giả lập dữ liệu mua hàng của 100 khách hàng (phân bổ cho 5 nhà phân phối) trong 2 năm (730 ngày). Script đã tích hợp các tính năng tính toán seasonality (tính chu kỳ theo tuần/tháng) và tính chu kỳ mua sắm của các khách hàng VIP / Thường. Dữ liệu sau khi sinh được lưu vào thư mục `Data/`.
- `LightGBM/`: Thư mục chứa mã nguồn chính của mô hình dự đoán.
  - `preprocessing.py`: Xử lý dữ liệu thời gian, encode các biến phân loại, và trích xuất hơn 50 đặc trưng (feature engineering) bao gồm lag features (T-1 đến T-7), độ biến động (std_dev), recency, và xu hướng rolling window (7 ngày, 30 ngày). Hàm chia dữ liệu train/val/test theo thời gian (Time-series split) cũng nằm ở đây.
  - `model.py`: Chứa các siêu tham số (hyperparameters) cấu hình và hàm huấn luyện cho mô hình LightGBM. Nó sử dụng `joblib` để lưu mô hình huấn luyện dưới định dạng `.joblib`.
  - `metrics.py`: Định nghĩa các hàm đánh giá sai số của mô hình. Bao gồm MAE, RMSE, R² Score, MAPE và đặc biệt là độ chính xác tùy chỉnh **Accuracy ±5 đơn** (được đo dựa trên tỷ lệ dự đoán sai số tuyệt đối không quá 5 đơn).
  - `run_train.py`: Script chính dùng để điều phối toàn bộ quy trình: gọi hàm chuẩn bị dữ liệu, huấn luyện mô hình, đánh giá, in feature importance và lưu mô hình.

## Hướng dẫn sử dụng

1. **Sinh dữ liệu mẫu:**
   Mở terminal và chạy lệnh:
   ```bash
   python data_generate.py
   ```
   Điều này sẽ tạo ra file `lightgbm_feature_matrix.xlsx` bên trong thư mục `Data/` với khoảng 73.000 dòng dữ liệu.

2. **Huấn luyện mô hình:**
   Chạy lệnh:
   ```bash
   python LightGBM/run_train.py
   ```
   Kết quả của quá trình sẽ in ra các metrics trên tập Validation và tập Test, cùng với Top 10 Features quan trọng nhất. Mô hình sẽ được lưu tại `LightGBM/saved_model.joblib`.

## Kết quả đạt được

Mô hình đã được tối ưu hóa siêu tham số cùng với quá trình feature engineering kỹ lưỡng, ghi nhận kết quả:
- **Tập Train/Val/Test Split**: 70% / 15% / 15% (theo thứ tự thời gian)
- **Accuracy (±5 đơn)** trên tập Test: **> 88%**
- Mô hình nhận diện cực tốt chu kỳ mua hàng (Seasonality), với Feature quan trọng nhất là số lượng mua hàng cùng ngày của tuần trước (`orders_T_7` và `orders_same_day_last_week`).
