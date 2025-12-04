import pandas as pd
import matplotlib.pyplot as plt

# Đọc dữ liệu gốc
path = "D:/Downloads/CDTN_KPDL/tragic_prediction_project/"
df_train_raw = pd.read_csv(path + "train.csv")

# Kiểm tra xem cột 'max_velocity' có tồn tại trong dữ liệu không
if "max_velocity" not in df_train_raw.columns:
    raise ValueError("Cột 'max_velocity' không tồn tại trong train.csv!")

# Vẽ biểu đồ histogram cho max_velocity
plt.figure(figsize=(10, 6))
plt.hist(df_train_raw['max_velocity'].dropna(), bins=30, color='skyblue', edgecolor='black')
plt.title("Phân bố giá trị của max_velocity", fontsize=16)
plt.xlabel("Giá trị max_velocity", fontsize=12)
plt.ylabel("Tần suất", fontsize=12)
plt.grid(True)
plt.show()
