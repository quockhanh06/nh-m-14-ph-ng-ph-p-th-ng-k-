import os
import sys
import numpy as np
import pandas as pd

THU_MUC = os.path.dirname(os.path.abspath(__file__))
FILE_VAO = sys.argv[1] if len(sys.argv) > 1 else os.path.join(THU_MUC, "hn12_eye.sav")

# Mã "không áp dụng / không trả lời" theo hướng dẫn KNHANES: (không áp dụng, không trả lời)
CAP_MA = [(8888, 9999), (888.88, 999.99), (888, 999), (88, 99), (8, 9)]

# Biến mà các giá trị 8, 9... là MÃ THẬT (vùng, tuổi, tầng...), không phải mã "không áp dụng"
BO_QUA_MA = {"ID", "ID_FAM", "REGION", "KSTRATA", "PSU", "AGE", "AGE_MONT", "SEX", "YEAR",
             "TOWN_T", "APT_T", "INCM", "HO_INCM", "INCM5", "HO_INCM5", "EDU", "OCCP"}

# ---------------------------------------------------------------
# Đọc dữ liệu
# ---------------------------------------------------------------
def doc_du_lieu(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".sav":
        try:
            import pyreadstat
        except ImportError:
            raise SystemExit("Thiếu thư viện đọc .sav. Gõ vào Terminal:  pip install pyreadstat")
        df, meta = pyreadstat.read_sav(path)
        return df, dict(zip(meta.column_names, meta.column_labels))
    try:
        return pd.read_csv(path, encoding="utf-8-sig"), {}
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949"), {}


df, NHAN = doc_du_lieu(FILE_VAO)
TRA = {c.upper(): c for c in df.columns}          # tra tên cột không phân biệt hoa/thường


def cot(ten):
    return TRA.get(ten.upper())


BAO_CAO = []


def in_ra(s=""):
    print(s)
    BAO_CAO.append(s)


def tieu_de(s):
    in_ra("\n" + "=" * 78)
    in_ra(s)
    in_ra("=" * 78)


# ---------------------------------------------------------------
# 1. CẤU TRÚC TỔNG QUAN
# ---------------------------------------------------------------
tieu_de("1. CẤU TRÚC TỔNG QUAN")
in_ra(f"File: {os.path.basename(FILE_VAO)}")
in_ra(f"Số dòng (người): {len(df)} | Số cột (biến): {df.shape[1]}")
so = df.select_dtypes(include="number").shape[1]
in_ra(f"Biến số: {so} | Biến chữ: {df.shape[1] - so}")
in_ra(f"Dung lượng trong bộ nhớ: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
in_ra(f"Dòng trùng lặp hoàn toàn: {df.duplicated().sum()}")
tong_o = df.shape[0] * df.shape[1]
in_ra(f"Tỷ lệ ô trống toàn bảng: {df.isna().sum().sum() / tong_o * 100:.1f}%")

# ---------------------------------------------------------------
# 2. ĐỊNH DANH VÀ THIẾT KẾ MẪU
# ---------------------------------------------------------------
tieu_de("2. ĐỊNH DANH, TRỌNG SỐ VÀ THIẾT KẾ MẪU")
c_id = cot("ID")
if c_id:
    in_ra(f"ID: {df[c_id].nunique()} giá trị khác nhau / {len(df)} dòng | "
          f"ID trùng: {df[c_id].duplicated().sum()} | ID thiếu: {df[c_id].isna().sum()}")
c_fam = cot("ID_FAM")
if c_fam:
    size = df.groupby(c_fam).size()
    in_ra(f"Hộ gia đình: {size.shape[0]} hộ | số người/hộ: tối đa {size.max()} | hộ có >=2 người: {(size > 1).sum()}")

c_tang, c_psu = cot("KSTRATA"), cot("PSU")
if c_tang and c_psu:
    n_tang = df[c_tang].nunique()
    n_cum = df.groupby([c_tang, c_psu]).ngroups
    cum_tang = df.groupby(c_tang)[c_psu].nunique()
    in_ra(f"Số tầng (KSTRATA): {n_tang} | số cụm (PSU): {n_cum} | bậc tự do thiết kế: {n_cum - n_tang}")
    in_ra(f"Số cụm mỗi tầng: nhỏ nhất {cum_tang.min()}, lớn nhất {cum_tang.max()}")
    if (cum_tang < 2).any():
        in_ra("  !! CÓ TẦNG CHỈ CÓ 1 CỤM: không ước lượng được phương sai cho tầng đó")
    lap = (df.groupby(c_psu)[c_tang].nunique() > 1).sum()
    in_ra(f"Mã PSU xuất hiện ở nhiều tầng: {lap} (nếu >0, phải ghép tầng+PSU để định danh cụm)")

cac_wt = [c for c in df.columns if c.upper().startswith("WT_")]
bang_wt = []
for c in cac_wt:
    w = df[c]
    bang_wt.append({"Trọng số": c, "Thiếu": int(w.isna().sum()), "<=0": int((w <= 0).sum()),
                    "Nhỏ nhất": w.min(), "Lớn nhất": w.max(), "Tổng": round(w.sum())})
if bang_wt:
    in_ra("\nCác biến trọng số (Thiếu = người không thuộc nhóm được gán trọng số này):")
    in_ra(pd.DataFrame(bang_wt).round(1).to_string(index=False))
c_wte = cot("WT_ITVEX")
if c_wte:
    w = df[c_wte].dropna()
    cv = w.std(ddof=0) / w.mean()
    in_ra(f"\nWT_ITVEX (dùng cho khảo sát + khám mắt): hệ số thiết kế Kish ~ {1 + cv ** 2:.2f}, "
          f"cỡ mẫu hiệu dụng ~ {len(w) / (1 + cv ** 2):,.0f}")

# ---------------------------------------------------------------
# 3. KIỂM TRA TỪNG BIẾN: thiếu, mã đặc biệt, độ tuổi hợp lệ, ngoại lai
# ---------------------------------------------------------------
tieu_de("3. KIỂM TRA TỪNG BIẾN (chi tiết đầy đủ trong bao_cao_kiem_tra_bien.csv)")
c_tuoi = cot("AGE")


def chon_cap_ma(vals):
    """Chọn cặp mã đặc biệt ứng với biến này (ưu tiên cặp lớn nhất đang có mặt)."""
    for a, b in CAP_MA:
        if (vals == a).any() or (vals == b).any():
            return a, b
    return None


dong = []
for c in df.columns:
    s = df[c]
    ban_ghi = {"Biến": c, "Nhãn": str(NHAN.get(c, ""))[:45],
               "Kiểu": "số" if pd.api.types.is_numeric_dtype(s) else "chữ",
               "Số có giá trị": int(s.notna().sum()), "Số ô trống": int(s.isna().sum()),
               "% trống": round(s.isna().mean() * 100, 1), "Số giá trị khác nhau": int(s.nunique())}
    if pd.api.types.is_numeric_dtype(s):
        v = s.dropna()
        ban_ghi.update({"Min": v.min() if len(v) else np.nan, "Max": v.max() if len(v) else np.nan,
                        "Trung bình": round(v.mean(), 2) if len(v) else np.nan})
        cap = None if c.upper() in BO_QUA_MA else chon_cap_ma(v)
        ma_khong_ap_dung = ma_khong_tl = 0
        hop_le = s.notna()
        if cap:
            ma_khong_ap_dung, ma_khong_tl = int((s == cap[0]).sum()), int((s == cap[1]).sum())
            hop_le = s.notna() & ~s.isin(cap)
            ban_ghi["Cặp mã đặc biệt"] = f"{cap[0]}/{cap[1]}"
        ban_ghi["Số mã 'không áp dụng'"] = ma_khong_ap_dung
        ban_ghi["Số mã 'không trả lời'"] = ma_khong_tl
        ban_ghi["Số hợp lệ"] = int(hop_le.sum())
        # Cần xử lý nếu mã đặc biệt trùng giá trị lớn nhất hoặc biến có ít mức (biến phân loại)
        can = bool(cap) and (ma_khong_ap_dung + ma_khong_tl > 0) and (
            v.max() in cap or s.nunique() <= 25)
        ban_ghi["CẦN ĐỔI MÃ -> NaN"] = "CÓ" if can else ""
        # Độ tuổi của người có dữ liệu hợp lệ -> suy ra quy tắc "ai được hỏi/khám"
        if c_tuoi and c != c_tuoi and hop_le.sum():
            t = df.loc[hop_le, c_tuoi]
            ban_ghi["Tuổi hợp lệ từ"] = t.min()
            ban_ghi["Tuổi hợp lệ đến"] = t.max()
        # Ngoại lai cực đoan (ngoài 3 lần IQR) cho biến liên tục
        hv = s[hop_le].dropna()
        if s.nunique() > 25 and len(hv) > 20 and not c.upper().startswith("WT_"):
            ban_ghi["Min hợp lệ"], ban_ghi["Max hợp lệ"] = hv.min(), hv.max()
            q1, q3 = hv.quantile(0.25), hv.quantile(0.75)
            iqr = q3 - q1
            ban_ghi["Ngoại lai cực đoan"] = int(((hv < q1 - 3 * iqr) | (hv > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
    else:
        ban_ghi["Ví dụ giá trị"] = ", ".join(map(str, s.dropna().unique()[:3]))
    dong.append(ban_ghi)

bang_bien = pd.DataFrame(dong)
bang_bien.to_csv(os.path.join(THU_MUC, "bao_cao_kiem_tra_bien.csv"), index=False, encoding="utf-8-sig")

hang = bang_bien[bang_bien["Số giá trị khác nhau"] <= 1]
in_ra(f"\n(a) Biến hằng số hoặc rỗng hoàn toàn (nên bỏ): {len(hang)}")
if len(hang):
    in_ra("    " + ", ".join(hang["Biến"]))

nhieu = bang_bien[bang_bien["% trống"] >= 50]
in_ra(f"\n(b) Biến trống >= 50% (thường do thiết kế khảo sát hoặc không dùng được): {len(nhieu)}")
for _, r in nhieu.iterrows():
    in_ra(f"    {r['Biến']:14s} {r['% trống']:5.1f}%  {r['Nhãn']}")

if "CẦN ĐỔI MÃ -> NaN" in bang_bien:
    ma = bang_bien[bang_bien["CẦN ĐỔI MÃ -> NaN"] == "CÓ"]
    in_ra(f"\n(c) Biến có mã 'không áp dụng / không trả lời' lẫn trong dữ liệu (PHẢI đổi thành NaN): {len(ma)}")
    in_ra("    Gom theo khoảng tuổi của người có dữ liệu hợp lệ (cho biết ai được hỏi/khám):")
    if "Tuổi hợp lệ từ" in ma:
        for (tu, den), g in ma.groupby(["Tuổi hợp lệ từ", "Tuổi hợp lệ đến"]):
            ds = ", ".join(g["Biến"].tolist()[:8]) + (" ..." if len(g) > 8 else "")
            in_ra(f"    - Tuổi {tu:.0f}-{den:.0f}: {len(g)} biến  ({ds})")
    in_ra("    Danh sách đầy đủ + số lượng từng mã: xem bao_cao_kiem_tra_bien.csv (lọc cột 'CẦN ĐỔI MÃ -> NaN').")
    in_ra("    Lưu ý: biến có cả mã 8, 9 là mức hợp lệ (như mã thị lực 1-16) đã được ưu tiên cặp 88/99.")

if "Ngoại lai cực đoan" in bang_bien:
    ng = bang_bien[bang_bien["Ngoại lai cực đoan"].fillna(0) > 0]
    in_ra(f"\n(d) Biến liên tục có ngoại lai cực đoan (sau khi loại mã đặc biệt): {len(ng)}")
    if len(ng):
        in_ra(ng[["Biến", "Min hợp lệ", "Max hợp lệ", "Ngoại lai cực đoan"]].to_string(index=False))
        in_ra("    (Trọng số WT_* không xét ngoại lai: phân bố lệch phải là bình thường của khảo sát.)")
        in_ra("    Ngoại lai chỉ là CẢNH BÁO để xem lại, không tự động xóa.")

# ---------------------------------------------------------------
# 4. KIỂM TRA TÍNH HỢP LÝ VÀ NHẤT QUÁN
# ---------------------------------------------------------------
tieu_de("4. KIỂM TRA TÍNH HỢP LÝ VÀ NHẤT QUÁN")
if c_tuoi:
    a = df[c_tuoi]
    in_ra(f"Tuổi: {a.min():.0f} - {a.max():.0f} | trung vị {a.median():.0f} | thiếu {a.isna().sum()}")
    in_ra(f"  Số người đúng bằng tuổi tối đa ({a.max():.0f}) = {int((a == a.max()).sum())} "
          "(tuổi bị gộp ở mức trần theo quy định ẩn danh của KNHANES)")
    in_ra(f"  Tuổi ngoài khoảng 0-120: {int(((a < 0) | (a > 120)).sum())}")
    in_ra("  Phân bố nhóm tuổi: " + ", ".join(
        f"{k}: {v}" for k, v in pd.cut(a, [-1, 11, 18, 39, 59, 79, 200],
        labels=["<12", "12-18", "19-39", "40-59", "60-79", "80+"]).value_counts().sort_index().items()))

for ten, hop_le in [("SEX", [1, 2]), ("YEAR", [2012]), ("TOWN_T", [1, 2])]:
    c = cot(ten)
    if c:
        ngoai = int((~df[c].isin(hop_le) & df[c].notna()).sum())
        in_ra(f"{ten}: các giá trị = {sorted(df[c].dropna().unique().tolist())[:10]} | ngoài {hop_le}: {ngoai}")
c_vung = cot("REGION")
if c_vung:
    in_ra(f"REGION: {df[c_vung].nunique()} vùng, giá trị {sorted(df[c_vung].dropna().unique().tolist())}")

c_dg, c_ds = cot("E_DES_DG"), cot("E_DES_DS")
if c_dg and c_ds:
    in_ra("\nKhô mắt: chẩn đoán (hàng) x triệu chứng (cột), giữ nguyên mã gốc:")
    in_ra(pd.crosstab(df[c_dg].fillna(-1), df[c_ds].fillna(-1), margins=True).to_string())
    in_ra("  (-1 = ô trống; 1 = có, 2 = không; 8/9 = không áp dụng/không trả lời)")

# Các biến cờ bệnh E_VS_*: chỉ được phép nhận giá trị 0/1 hoặc trống
cac_vs = [c for c in df.columns if c.upper().startswith("E_VS_")]
if cac_vs:
    la = []
    for c in cac_vs:
        v = df[c].dropna()
        ngoai = int((~v.isin([0, 1])).sum())
        if ngoai:
            la.append(f"{c} ({ngoai} giá trị ngoài 0/1)")
    in_ra(f"\nBiến cờ bệnh E_VS_*: {len(cac_vs)} biến | biến có giá trị lạ: {la if la else 'không có'}")

# ---------------------------------------------------------------
# 5. KẾT LUẬN VÀ VIỆC CẦN LÀM
# ---------------------------------------------------------------
tieu_de("5. VIỆC CẦN LÀM TIẾP THEO")
in_ra("1) Mở bao_cao_kiem_tra_bien.csv bằng Excel, lọc cột 'CẦN ĐỔI MÃ -> NaN' = CÓ.")
in_ra("2) Tra hướng dẫn KNHANES xác nhận ý nghĩa mã 8/9 của từng biến đó rồi đổi thành NaN.")
in_ra("3) Bỏ biến hằng số / rỗng; xem lại biến trống >= 50% (thường là quy tắc ai được hỏi).")
in_ra("4) Giữ nguyên KSTRATA, PSU, WT_* để phân tích có trọng số sau này.")
in_ra("5) Cột 'Tuổi hợp lệ từ/đến' cho biết đối tượng của từng mục khám: dùng để chọn đúng nhóm tuổi.")

with open(os.path.join(THU_MUC, "bao_cao_kiem_tra_tong_quan.txt"), "w", encoding="utf-8-sig") as f:
    f.write("\n".join(BAO_CAO))
print("\nĐã lưu: bao_cao_kiem_tra_bien.csv và bao_cao_kiem_tra_tong_quan.txt")