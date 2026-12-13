import os
import numpy as np
import pandas as pd

THU_MUC = os.path.dirname(os.path.abspath(__file__))
FILE_VAO = os.path.join(THU_MUC, "du_lieu_kho_mat_sach_2012.csv")
FILE_RA = os.path.join(THU_MUC, "du_lieu_kho_mat_phan_tich_2012.csv")

df = pd.read_csv(FILE_VAO, encoding="utf-8-sig")
print(f"Đã đọc: {df.shape[0]} dòng, {df.shape[1]} cột")

# ---------------------------------------------------------------
# 1. Bỏ cột rỗng và cột hằng số
# ---------------------------------------------------------------
cot_rong = [c for c in df.columns if df[c].isna().all()]
df = df.drop(columns=cot_rong)

cot_hang = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
df = df.drop(columns=cot_hang)
print(f"Đã bỏ cột rỗng: {cot_rong} | cột hằng số: {cot_hang}")

# ---------------------------------------------------------------
# 2. Mã hóa lại 1=Có, 2=Không -> 1=Có, 0=Không
#    (an toàn nếu chạy lại nhiều lần: giá trị 0 giữ nguyên)
# ---------------------------------------------------------------
COT_NHI_PHAN = ["E_Q_FAM", "E_PEO", "E_DES_dg", "E_DES_ds"]
for col in COT_NHI_PHAN:
    df[col] = df[col].where(df[col].isin([0, 1, 2]))   # mã lạ (8, 9...) -> NaN
    df[col] = df[col].replace({2.0: 0.0})

# ---------------------------------------------------------------
# 3. Mã hợp lệ của các biến phân loại; ngoài khoảng -> NaN
#    (8/9 = không áp dụng / không trả lời theo hướng dẫn KNHANES)
# ---------------------------------------------------------------
HOP_LE = {
    "sex": [1, 2],
    "town_t": [1, 2],
    "incm": [1, 2, 3, 4],
    "ho_incm": [1, 2, 3, 4],
    "edu": [1, 2, 3, 4],
    "occp": [1, 2, 3, 4, 5, 6, 7],
    "E_Q_EX": [1, 2, 3, 4, 5],
    "E_Q_SUN": [1, 2, 3],
    "E_VS_MYO": [0, 1],
    "E_VS_HYPER": [0, 1],
    "E_VS_AST": [0, 1],
    "E_VS_TY": [0, 1],
}
for col, hop_le in HOP_LE.items():
    if col in df.columns:
        so_la = (~df[col].isna() & ~df[col].isin(hop_le)).sum()
        if so_la:
            print(f"  Cảnh báo: {col} có {so_la} giá trị ngoài {hop_le} -> đặt NaN")
        df[col] = df[col].where(df[col].isin(hop_le))

# ---------------------------------------------------------------
# 4. Biến kết cục khô mắt
#    E_DES_dg: bác sĩ chẩn đoán | E_DES_ds: có triệu chứng (loại trừ thỉnh thoảng)
# ---------------------------------------------------------------
cd = df["E_DES_dg"]
tc = df["E_DES_ds"]

# 4a. Khô mắt gộp: 1 nếu CÓ chẩn đoán HOẶC có triệu chứng
#     0 nếu cả hai đều "không"; NaN nếu chưa đủ thông tin để kết luận
df["khomat_cd_hoac_tc"] = np.where(
    (cd == 1) | (tc == 1), 1.0,
    np.where((cd == 0) & (tc == 0), 0.0, np.nan),
)

# 4b. Biến 4 nhóm: 0=không, 1=chỉ triệu chứng, 2=chỉ chẩn đoán, 3=cả hai
nhom = pd.Series(np.nan, index=df.index)
nhom[(cd == 0) & (tc == 0)] = 0
nhom[(cd == 0) & (tc == 1)] = 1
nhom[(cd == 1) & (tc == 0)] = 2
nhom[(cd == 1) & (tc == 1)] = 3
df["khomat_4nhom"] = nhom

# ---------------------------------------------------------------
# 5. Nhóm tuổi (tuổi gốc bị gộp ở mức 80 theo hướng dẫn KNHANES)
# ---------------------------------------------------------------
nhan_tuoi = ["19-29", "30-39", "40-49", "50-59", "60-69", "70+"]
df["nhom_tuoi"] = pd.cut(
    df["age"], bins=[18, 29, 39, 49, 59, 69, 200], labels=range(1, 7)
).astype(float)
df["nhom_tuoi_nhan"] = pd.cut(
    df["age"], bins=[18, 29, 39, 49, 59, 69, 200], labels=nhan_tuoi
).astype(object)

# ---------------------------------------------------------------
# 6. Kiểm tra thiết kế mẫu phức hợp
# ---------------------------------------------------------------
print("\n=== KIỂM TRA THIẾT KẾ MẪU ===")
for c in ["kstrata", "psu", "wt_itvex"]:
    if c not in df.columns:
        raise SystemExit(f"Thiếu cột bắt buộc: {c}")
n_tang = df["kstrata"].nunique()
n_cum = df.groupby(["kstrata", "psu"]).ngroups
cum_moi_tang = df.groupby("kstrata")["psu"].nunique()
print(f"Số tầng: {n_tang} | số cụm (PSU): {n_cum} | bậc tự do thiết kế: {n_cum - n_tang}")
print(f"Số cụm mỗi tầng: nhỏ nhất {cum_moi_tang.min()}, lớn nhất {cum_moi_tang.max()}")
if (cum_moi_tang < 2).any():
    print("  CẢNH BÁO: có tầng chỉ có 1 cụm -> không ước lượng được phương sai cho tầng đó")

w = df["wt_itvex"]
cv = w.std(ddof=0) / w.mean()
deff = 1 + cv ** 2
print(f"Trọng số: min {w.min():.1f}, max {w.max():.1f}, tổng {w.sum():,.0f}")
print(f"Hệ số thiết kế Kish ~ {deff:.2f} -> cỡ mẫu hiệu dụng ~ {len(df) / deff:,.0f}")
if (w <= 0).any() or w.isna().any():
    print("  CẢNH BÁO: có trọng số <= 0 hoặc thiếu")

# ---------------------------------------------------------------
# 7. Lưu và báo cáo
# ---------------------------------------------------------------
df.to_csv(FILE_RA, index=False, encoding="utf-8-sig")

print("\n=== BÁO CÁO ===")
print(f"Đã xuất file: {FILE_RA}")
print(f"Kích thước: {df.shape[0]} dòng, {df.shape[1]} cột")
print(f"Đủ cả chẩn đoán & triệu chứng khô mắt: {len(df.dropna(subset=['E_DES_dg', 'E_DES_ds']))}")
print(f"Đủ 100% thông tin trên mọi cột: {len(df.dropna())}")

print("\nThiếu dữ liệu theo cột (chỉ hiện cột có thiếu):")
thieu = df.isna().sum()
thieu = thieu[thieu > 0].sort_values(ascending=False)
for c, n in thieu.items():
    print(f"  {c:20s} {n:5d}  ({n / len(df) * 100:4.1f}%)")

print("\nPhân bố biến kết cục (chưa trọng số):")
print(df["khomat_4nhom"].value_counts(dropna=False).sort_index().rename(
    {0: "0 = không", 1: "1 = chỉ triệu chứng", 2: "2 = chỉ chẩn đoán", 3: "3 = cả hai"}
).to_string())