import os
import pyreadstat
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
sav_path = os.path.join(current_dir, "hn12_eye.sav")

# 1. Đọc dữ liệu gốc
df, _ = pyreadstat.read_sav(sav_path, encoding="latin1")

# 2. Chọn lọc các biến cốt lõi cho nghiên cứu Hội chứng khô mắt
selected_cols = [
    "ID", "ID_fam", "year", "region", "town_t",
    "sex", "age", "incm", "ho_incm", "edu", "occp",
    "kstrata", "psu", "wt_itvex",
    "E_ex", "E_Q_EX", "E_Q_SUN", "E_Q_FAM", "E_Q_EXC", "E_PEO",
    "E_DES_dg", "E_DES_ds",
    "E_VS_MYO", "E_VS_HYPER", "E_VS_AST", "E_VS_TY"
]
df_clean = df[selected_cols].copy()

# 3. Lọc đối tượng trưởng thành (>= 19 tuổi) theo thiết kế khảo sát khô mắt của KNHANES
df_clean = df_clean[df_clean["age"] >= 19].copy()

# 4. Chuyển mã "Không áp dụng" (8, 88) và "Không biết/Không trả lời" (9, 99) thành NaN
missing_8_9 = ["E_DES_dg", "E_DES_ds", "E_Q_EX", "E_Q_SUN", "E_Q_FAM", "E_Q_EXC", "E_PEO",
               "E_VS_MYO", "E_VS_HYPER", "E_VS_AST", "E_VS_TY"]
for col in missing_8_9:
    df_clean[col] = df_clean[col].replace({8.0: pd.NA, 9.0: pd.NA, 88.0: pd.NA, 99.0: pd.NA})

# 5. Xuất ra tệp CSV sạch để chạy thống kê (SPSS / Python / R)
out_clean = os.path.join(current_dir, "du_lieu_kho_mat_sach_2012.csv")
df_clean.to_csv(out_clean, index=False, encoding="utf-8-sig")

print(f"Hoàn tất! Số mẫu người trưởng thành (>= 19 tuổi): {len(df_clean)} dòng, {df_clean.shape[1]} cột.")
print("\nPhân bố chẩn đoán khô mắt (1=Có, 2=Không):")
print(df_clean["E_DES_dg"].value_counts(dropna=False))
print("\nPhân bố triệu chứng khô mắt (1=Có, 2=Không):")
print(df_clean["E_DES_ds"].value_counts(dropna=False))