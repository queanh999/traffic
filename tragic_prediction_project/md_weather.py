# md_weather.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib
import matplotlib.pyplot as plt

# --- Đọc dữ liệu ---
df = pd.read_csv("D:/Downloads/CDTN_KPDL/tragic_prediction_project/train_weather_clean.csv")

# --- Tiền xử lý LOS ---
df["LOS"] = pd.to_numeric(df["LOS"], errors="coerce")
df["LOS"] = df["LOS"].fillna(df["LOS"].mean())

# --- Encode biến phân loại ---
categorical_cols = ["period", "street_name", "street_type", "weather_main"]
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].fillna("unknown").astype(str)
        df[col], _ = pd.factorize(df[col])

# --- Chọn features ---
feature_cols = [col for col in df.columns if col not in ["LOS", "date"]]
X = df[feature_cols].copy()
y = df["LOS"]

# --- Impute giá trị thiếu ---
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
imputer = SimpleImputer(strategy="mean")
X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

# --- Chia tập dữ liệu (70/15/15) ---
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# --- Chuẩn hóa ---
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_val[numeric_cols] = scaler.transform(X_val[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# --- Huấn luyện mô hình ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- Dự đoán ---
y_val_pred = model.predict(X_val)
y_test_pred = model.predict(X_test)

# --- Đánh giá mô hình ---
val_mse = mean_squared_error(y_val, y_val_pred)
val_r2 = r2_score(y_val, y_val_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"Validation - MSE: {val_mse:.4f}, R²: {val_r2:.4f}")
print(f"Test - MSE: {test_mse:.4f}, R²: {test_r2:.4f}")

# --- Hiển thị kết quả ---
result_df = pd.DataFrame({
    "LOS_true": y_test.values[:10],
    "LOS_pred_val": y_val_pred[:10],
    "LOS_pred_test": y_test_pred[:10]
})
print("\nSo sánh giá trị thật và dự đoán:")
print(result_df)

# --- Vẽ biểu đồ ---
plt.figure(figsize=(10,6))
index = range(len(result_df))
bar_width = 0.25

plt.bar([i - bar_width for i in index], result_df["LOS_true"], width=bar_width, label="LOS thật")
plt.bar(index, result_df["LOS_pred_val"], width=bar_width, label="Dự đoán Validation")
plt.bar([i + bar_width for i in index], result_df["LOS_pred_test"], width=bar_width, label="Dự đoán Test")

plt.xlabel("Mẫu")
plt.ylabel("LOS")
plt.title("So sánh LOS thật và dự đoán (Baseline Linear Regression + Weather)")
plt.legend()
plt.tight_layout()
plt.show()

# --- Lưu kết quả và mô hình ---
result_df.to_csv("baseline_weather_results.csv", index=False, encoding="utf-8-sig")
joblib.dump(model, "traffic_model_weather.pkl")
joblib.dump(scaler, "traffic_scaler_weather.pkl")
print("✅ Mô hình và scaler đã lưu thành công.")
