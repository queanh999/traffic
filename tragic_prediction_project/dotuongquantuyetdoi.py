import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Đọc dữ liệu gốc (thay đổi đường dẫn nếu cần thiết)
path = "D:/Downloads/CDTN_KPDL/tragic_prediction_project/"
df_train_raw = pd.read_csv(path + "train.csv")

# Xử lý cột LOS (chuyển đổi từ ký tự thành số)
if "LOS" not in df_train_raw.columns:
    raise ValueError("LOS không tồn tại trong train.csv!")

if df_train_raw["LOS"].dtype == object:
    mapping = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
    df_train_raw["LOS"] = df_train_raw["LOS"].map(mapping)

df_train_raw["LOS"] = df_train_raw["LOS"].fillna(df_train_raw["LOS"].mean())  # Lấp giá trị thiếu bằng giá trị trung bình

# Chọn các cột số (loại bỏ cột LOS)
df_train_numeric = df_train_raw.select_dtypes(include=[float, int])

# Tính toán mối tương quan giữa các biến và LOS
correlation_with_los = df_train_numeric.corr()['LOS'].drop('LOS')

# Lấy giá trị tuyệt đối của mối tương quan
correlation_with_los_abs = correlation_with_los.abs()

# Sắp xếp từ nhỏ đến lớn theo giá trị tuyệt đối
correlation_with_los_abs = correlation_with_los_abs.sort_values(ascending=True)

# In kết quả
print(correlation_with_los_abs)

# Vẽ biểu đồ barplot
plt.figure(figsize=(10, 8))
sns.barplot(x=correlation_with_los_abs.values, y=correlation_with_los_abs.index, palette='Blues')

# Hiển thị giá trị tương quan trên mỗi thanh
for index, value in enumerate(correlation_with_los_abs.values):
    plt.text(value, index, f'{value:.4f}', color='black', ha="left", va="center")

# Thêm tiêu đề và nhãn
plt.title("Mức độ tương quan giữa các biến và LOS (theo giá trị tuyệt đối)", fontsize=16)
plt.xlabel("Hệ số tương quan tuyệt đối", fontsize=12)
plt.ylabel("Tên biến", fontsize=12)

# Hiển thị biểu đồ
plt.show()
