import os
import math

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")                      # chỉ lưu file ảnh, không mở cửa sổ
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
except ImportError:
    raise SystemExit("Thiếu matplotlib. Gõ vào Terminal:  pip install matplotlib openpyxl")

try:
    from scipy import stats
except ImportError:
    stats = None

THU_MUC = os.path.dirname(os.path.abspath(__file__))
FILE_VAO = os.path.join(THU_MUC, "du_lieu_kho_mat_phan_tich_2012.csv")
FILE_HOI_QUY = os.path.join(THU_MUC, "ket_qua_hoi_quy_2012.csv")
THU_MUC_RA = os.path.join(THU_MUC, "bang_bieu_do_thi")
os.makedirs(THU_MUC_RA, exist_ok=True)

N_THO = 7444            # số người trong file thô hn12_eye (dùng cho sơ đồ chọn mẫu)
TUOI_TOI_THIEU = 19

# Các biến đưa vào Bảng 1 và Bảng 2 (sửa tại đây nếu muốn thêm/bớt)
BIEN_BANG = ["sex", "nhom_tuoi", "town_t", "edu", "ho_incm", "occp",
             "E_Q_SUN", "E_Q_FAM", "E_PEO", "E_VS_MYO", "E_VS_HYPER", "E_VS_AST", "E_VS_TY"]

TEN_BIEN = {
    "sex": "Giới", "nhom_tuoi": "Nhóm tuổi (năm)", "town_t": "Khu vực", "edu": "Học vấn",
    "ho_incm": "Thu nhập hộ", "occp": "Nghề nghiệp", "E_Q_SUN": "Tiếp xúc nắng mỗi ngày",
    "E_Q_FAM": "Tiền sử gia đình bệnh mắt", "E_PEO": "Từng phẫu thuật mắt",
    "E_VS_MYO": "Cận thị", "E_VS_HYPER": "Viễn thị", "E_VS_AST": "Loạn thị",
    "E_VS_TY": "Đục thủy tinh thể",
}
NHAN = {
    "sex": {1: "Nam", 2: "Nữ"},
    "nhom_tuoi": {1: "19-29", 2: "30-39", 3: "40-49", 4: "50-59", 5: "60-69", 6: "70+"},
    "town_t": {1: "Thành thị (dong)", 2: "Nông thôn (eup/myeon)"},
    "edu": {1: "Tiểu học trở xuống", 2: "THCS", 3: "THPT", 4: "Đại học trở lên"},
    "ho_incm": {1: "Thấp", 2: "Trung bình thấp", 3: "Trung bình cao", 4: "Cao"},
    "occp": {1: "Quản lý, chuyên gia", 2: "Nhân viên văn phòng", 3: "Dịch vụ, bán hàng",
             4: "Nông, lâm, ngư nghiệp", 5: "Thợ, vận hành máy", 6: "Lao động giản đơn",
             7: "Không có việc làm"},
    "E_Q_SUN": {1: "Dưới 2 giờ", 2: "2 đến dưới 5 giờ", 3: "Từ 5 giờ trở lên"},
    "E_Q_FAM": {0: "Không", 1: "Có"}, "E_PEO": {0: "Không", 1: "Có"},
    "E_VS_MYO": {0: "Không", 1: "Có"}, "E_VS_HYPER": {0: "Không", 1: "Có"},
    "E_VS_AST": {0: "Không", 1: "Có"}, "E_VS_TY": {0: "Không", 1: "Có"},
}
KET_CUC = [("E_DES_dg", "Khô mắt được chẩn đoán"),
           ("E_DES_ds", "Khô mắt có triệu chứng"),
           ("khomat_cd_hoac_tc", "Chẩn đoán hoặc triệu chứng")]
NHOM_4 = {0: "Không khô mắt", 1: "Chỉ có triệu chứng", 2: "Chỉ được chẩn đoán", 3: "Cả chẩn đoán và triệu chứng"}

# Màu (dễ phân biệt cả khi in đen trắng hoặc người mù màu)
XANH, CAM, XAM, DO, XANH_LA = "#2E75B6", "#ED7D31", "#9AA0A6", "#C0392B", "#548235"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white",
    "savefig.dpi": 300, "savefig.facecolor": "white",
})


def so(n):
    """Số nguyên với dấu chấm ngăn cách hàng nghìn kiểu Việt Nam."""
    return f"{int(n):,}".replace(",", ".")


# =====================================================================
# ĐỌC DỮ LIỆU
# =====================================================================
if not os.path.exists(FILE_VAO):
    raise SystemExit(f"Không tìm thấy {FILE_VAO}\nHãy chạy buoc1_chot_du_lieu_moi.py trước.")
df = pd.read_csv(FILE_VAO, encoding="utf-8-sig")
df["_cum"] = df["kstrata"].astype(int).astype(str) + "_" + df["psu"].astype(str)
BAC_TU_DO = df["_cum"].nunique() - df["kstrata"].nunique()
print(f"Đã đọc {len(df)} dòng, {df.shape[1] - 1} cột | {df['kstrata'].nunique()} tầng, "
      f"{df['_cum'].nunique()} cụm, bậc tự do {BAC_TU_DO}")


# =====================================================================
# ƯỚC LƯỢNG CÓ THIẾT KẾ MẪU
# =====================================================================
def t_toi_han():
    return stats.t.ppf(0.975, BAC_TU_DO) if stats else 1.96


def ma_tran_b(U, tang, cum):
    U = np.asarray(U, dtype=float)
    if U.ndim == 1:
        U = U[:, None]
    p = U.shape[1]
    tmp = pd.DataFrame(U, columns=list(range(p)))
    tmp["t"], tmp["c"] = np.asarray(tang), np.asarray(cum)
    tong = tmp.groupby(["t", "c"])[list(range(p))].sum()
    B = np.zeros((p, p))
    for _, g in tong.groupby(level=0):
        n = len(g)
        if n >= 2:
            z = g.values - g.values.mean(axis=0)
            B += n / (n - 1) * (z.T @ z)
    return B


def ty_le(d, y, mask=None):
    """Tỷ lệ có trọng số (%) của biến 0/1 y, trong nhóm 'mask', CI 95% theo logit."""
    if mask is None:
        mask = pd.Series(True, index=d.index)
    dung = (d[y].notna() & mask).astype(float)
    n = int(dung.sum())
    if n == 0:
        return dict(p=np.nan, lo=np.nan, hi=np.nan, n=0)
    W = d["wt_itvex"] * dung
    p = float((W * d[y].fillna(0.0)).sum() / W.sum())
    z = W * (d[y].fillna(0.0) - p) / W.sum()
    se = math.sqrt(ma_tran_b(z.values, d["kstrata"], d["_cum"])[0, 0])
    if 0 < p < 1:
        sl, lg, t = se / (p * (1 - p)), math.log(p / (1 - p)), t_toi_han()
        lo, hi = 1 / (1 + math.exp(-(lg - t * sl))), 1 / (1 + math.exp(-(lg + t * sl)))
    else:
        lo = hi = p
    return dict(p=p * 100, lo=lo * 100, hi=hi * 100, n=n)


def chuoi_ci(r):
    return "" if r["n"] == 0 else f"{r['p']:.1f} ({r['lo']:.1f}–{r['hi']:.1f})"


def chi_so_muc(d, bien, ma):
    """Tỷ lệ có trọng số của mức 'ma' của biến 'bien' trong số người có giá trị hợp lệ."""
    d = d.copy()
    d["_ind"] = (d[bien] == ma).astype(float).where(d[bien].notna())
    return ty_le(d, "_ind")


# =====================================================================
# BẢNG 1: ĐẶC ĐIỂM ĐỐI TƯỢNG NGHIÊN CỨU
# =====================================================================
dong1 = [{"Đặc điểm": "Tổng số người", "n": len(df), "% chưa trọng số": "", "% có trọng số": "", "KTC 95%": ""}]
tuoi = df["age"]
dong1.append({"Đặc điểm": "Tuổi (năm), trung bình ± độ lệch chuẩn", "n": int(tuoi.notna().sum()),
              "% chưa trọng số": f"{tuoi.mean():.1f} ± {tuoi.std():.1f}", "% có trọng số": "", "KTC 95%": ""})
for bien in BIEN_BANG:
    if bien not in df.columns:
        continue
    n_hl = int(df[bien].notna().sum())
    thieu = len(df) - n_hl
    dong1.append({"Đặc điểm": f"{TEN_BIEN[bien]}" + (f"  (thiếu {thieu})" if thieu else ""),
                  "n": n_hl, "% chưa trọng số": "", "% có trọng số": "", "KTC 95%": ""})
    for ma, nhan in NHAN[bien].items():
        n_muc = int((df[bien] == ma).sum())
        r = chi_so_muc(df, bien, ma)
        dong1.append({"Đặc điểm": f"    {nhan}", "n": n_muc,
                      "% chưa trọng số": round(n_muc / n_hl * 100, 1) if n_hl else "",
                      "% có trọng số": round(r["p"], 1), "KTC 95%": f"{r['lo']:.1f}–{r['hi']:.1f}"})
bang1 = pd.DataFrame(dong1)

# =====================================================================
# BẢNG 2: TỶ LỆ KHÔ MẮT THEO ĐẶC ĐIỂM (có trọng số, KTC 95%)
# =====================================================================
dong2 = []
tat_ca = {"Đặc điểm": "Tất cả", "Mức": "", "N nhóm": len(df)}
for y, ten in KET_CUC:
    tat_ca[f"{ten} % (KTC 95%)"] = chuoi_ci(ty_le(df, y))
dong2.append(tat_ca)
for bien in BIEN_BANG:
    if bien not in df.columns:
        continue
    for ma, nhan in NHAN[bien].items():
        mask = df[bien] == ma
        r = {"Đặc điểm": TEN_BIEN[bien], "Mức": nhan, "N nhóm": int(mask.sum())}
        for y, ten in KET_CUC:
            r[f"{ten} % (KTC 95%)"] = chuoi_ci(ty_le(df, y, mask))
        dong2.append(r)
bang2 = pd.DataFrame(dong2)

# =====================================================================
# BẢNG 3: DỮ LIỆU THIẾU
# =====================================================================
cot_hien_thi = [c for c in df.columns if c != "_cum"]
thieu_df = pd.DataFrame({"Biến": cot_hien_thi,
                         "N thiếu": [int(df[c].isna().sum()) for c in cot_hien_thi]})
thieu_df["% thiếu"] = (thieu_df["N thiếu"] / len(df) * 100).round(1)
thieu_df["N hợp lệ"] = len(df) - thieu_df["N thiếu"]
bang3 = thieu_df.sort_values("N thiếu", ascending=False).reset_index(drop=True)

# =====================================================================
# BẢNG 4: 4 NHÓM KHÔ MẮT (chẩn đoán x triệu chứng)
# =====================================================================
dong4 = []
n_hl4 = int(df["khomat_4nhom"].notna().sum())
for ma, nhan in NHOM_4.items():
    n = int((df["khomat_4nhom"] == ma).sum())
    r = chi_so_muc(df, "khomat_4nhom", ma)
    dong4.append({"Nhóm": nhan, "n": n, "% chưa trọng số": round(n / n_hl4 * 100, 1),
                  "% có trọng số": round(r["p"], 1), "KTC 95%": f"{r['lo']:.1f}–{r['hi']:.1f}"})
bang4 = pd.DataFrame(dong4)

# =====================================================================
# BẢNG 5: SƠ ĐỒ CHỌN MẪU
# =====================================================================
n_nl = len(df)
n_du = n_hl4
n_gop = int(df["khomat_cd_hoac_tc"].notna().sum())
bang5 = pd.DataFrame([
    ["Dữ liệu thô KNHANES 2012 (hn12_eye)", N_THO, "", ""],
    [f"Loại người dưới {TUOI_TOI_THIEU} tuổi", n_nl, N_THO - n_nl,
     "Câu hỏi khô mắt không áp dụng cho nhóm tuổi này"],
    [f"Người từ {TUOI_TOI_THIEU} tuổi trở lên", n_nl, "", ""],
    ["Có đủ chẩn đoán và triệu chứng khô mắt", n_du, n_nl - n_du,
     "Thiếu ít nhất một thông tin; giữ trong file, loại theo từng phân tích"],
    ["Xác định được kết cục gộp (chẩn đoán hoặc triệu chứng)", n_gop, n_nl - n_gop, ""],
], columns=["Bước", "N còn lại", "N bị loại / thiếu", "Ghi chú"])

ghi_chu = pd.DataFrame([
    ("Nguồn", "KNHANES 2012 (hn12_eye), người từ 19 tuổi trở lên."),
    ("Trọng số / thiết kế mẫu", "wt_itvex; tầng kstrata; cụm psu. Phương sai tuyến tính hóa Taylor."),
    ("Khoảng tin cậy", "KTC 95% tính theo thang logit, bậc tự do = số cụm - số tầng."),
    ("% chưa trọng số", "Chỉ để mô tả mẫu. KHÔNG dùng để suy ra tỷ lệ trong dân số."),
    ("Dữ liệu thiếu", "Tỷ lệ tính trên số người có giá trị hợp lệ của từng biến."),
    ("Bảng 2", "Mỗi ô là tỷ lệ khô mắt trong nhóm đó. Chưa hiệu chỉnh nhiễu; xem kết quả hồi quy để hiệu chỉnh."),
    ("Diễn giải", "Cắt ngang một năm: chỉ nói về mối liên quan, không phải nhân quả."),
], columns=["Mục", "Nội dung"])

BANG = [("Bảng 1 Đặc điểm mẫu", bang1, "bang1_dac_diem_mau.csv"),
        ("Bảng 2 Tỷ lệ khô mắt", bang2, "bang2_ty_le_kho_mat.csv"),
        ("Bảng 3 Dữ liệu thiếu", bang3, "bang3_du_lieu_thieu.csv"),
        ("Bảng 4 Nhóm khô mắt", bang4, "bang4_nhom_kho_mat.csv"),
        ("Bảng 5 Sơ đồ chọn mẫu", bang5, "bang5_so_do_chon_mau.csv"),
        ("Ghi chú", ghi_chu, "ghi_chu.csv")]
for _, b, ten_file in BANG:
    b.to_csv(os.path.join(THU_MUC_RA, ten_file), index=False, encoding="utf-8-sig")

try:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(os.path.join(THU_MUC_RA, "bang_bieu_2012.xlsx"), engine="openpyxl") as xw:
        for ten_sheet, b, _ in BANG:
            b.to_excel(xw, sheet_name=ten_sheet[:31], index=False)
        for ws in xw.sheets.values():
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="1F4E78")
                c.alignment = Alignment(wrap_text=True, vertical="center")
            ws.freeze_panes = "A2"
            for i, col in enumerate(ws.columns, 1):
                dai = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, dai + 2), 70)
    print("Đã lưu bảng: bang_bieu_2012.xlsx (+ các file CSV)")
except ImportError:
    print("Chưa cài openpyxl nên chưa tạo .xlsx (các file CSV vẫn có). Gõ:  pip install openpyxl")


def luu(fig, ten):
    fig.savefig(os.path.join(THU_MUC_RA, ten), bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu hình: {ten}")


NGUON = "Nguồn: KNHANES 2012. Ước lượng có trọng số theo thiết kế mẫu phức hợp."

# =====================================================================
# HÌNH 1: SƠ ĐỒ CHỌN MẪU
# =====================================================================
fig, ax = plt.subplots(figsize=(9, 7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")


def hop(x, y, rong, cao, chu, mau="#EAF1F8", vien=XANH):
    ax.add_patch(FancyBboxPatch((x - rong / 2, y - cao / 2), rong, cao, boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc=mau, ec=vien, lw=1.5))
    ax.text(x, y, chu, ha="center", va="center", fontsize=10)


def mui_ten(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.4))


hop(4.2, 9.0, 5.4, 1.2, f"Dữ liệu thô KNHANES 2012 (hn12_eye)\nN = {so(N_THO)}")
hop(7.9, 6.9, 3.6, 1.5, f"Loại: dưới {TUOI_TOI_THIEU} tuổi\nn = {so(N_THO - n_nl)}\n(câu hỏi khô mắt không áp dụng)",
    mau="#FDF0E6", vien=CAM)
hop(4.2, 5.2, 5.4, 1.2, f"Người từ {TUOI_TOI_THIEU} tuổi trở lên\nN = {so(n_nl)}")
hop(2.6, 2.0, 4.4, 1.6, f"Đủ thông tin chẩn đoán\nvà triệu chứng khô mắt\nn = {so(n_du)}", mau="#EAF4E4", vien=XANH_LA)
hop(7.5, 2.0, 4.4, 1.6, f"Thiếu ≥ 1 thông tin khô mắt\nn = {so(n_nl - n_du)}\n(loại theo từng phân tích)", mau="#F2F2F2", vien=XAM)
mui_ten(4.2, 8.4, 4.2, 5.8)
mui_ten(4.2, 6.9, 6.1, 6.9)
mui_ten(3.2, 4.6, 2.6, 2.8)
mui_ten(5.2, 4.6, 7.0, 2.8)
ax.set_title("Hình 1. Sơ đồ chọn mẫu", loc="left", fontsize=12)
luu(fig, "hinh1_so_do_chon_mau.png")

# =====================================================================
# HÌNH 2: THÁP TUỔI - GIỚI CỦA MẪU (số người thực tế, chưa trọng số)
# =====================================================================
nam = df[df["sex"] == 1].groupby("nhom_tuoi").size().reindex(range(1, 7), fill_value=0)
nu = df[df["sex"] == 2].groupby("nhom_tuoi").size().reindex(range(1, 7), fill_value=0)
nhan_tuoi = [NHAN["nhom_tuoi"][k] for k in range(1, 7)]
fig, ax = plt.subplots(figsize=(8, 5))
y = np.arange(6)
ax.barh(y, -nam.values, color=XANH, label=f"Nam (n = {so(nam.sum())})")
ax.barh(y, nu.values, color=CAM, label=f"Nữ (n = {so(nu.sum())})")
for i in range(6):
    ax.text(-nam.values[i] - 8, i, so(nam.values[i]), ha="right", va="center", fontsize=9)
    ax.text(nu.values[i] + 8, i, so(nu.values[i]), ha="left", va="center", fontsize=9)
ax.set_yticks(y, nhan_tuoi)
gioi_han = max(nam.max(), nu.max()) * 1.2
ax.set_xlim(-gioi_han, gioi_han)
ax.set_xticks(ax.get_xticks(), [so(abs(t)) for t in ax.get_xticks()])
ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("Số người trong mẫu (chưa trọng số)")
ax.set_ylabel("Nhóm tuổi (năm)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
ax.set_title("Hình 2. Cơ cấu tuổi và giới của mẫu nghiên cứu", loc="left")
luu(fig, "hinh2_thap_tuoi_gioi.png")

# =====================================================================
# HÌNH 3: DỮ LIỆU THIẾU
# =====================================================================
TEN_CHART = {"E_VS_MYO": "Cận thị (E_VS_MYO)", "E_VS_HYPER": "Viễn thị (E_VS_HYPER)",
             "E_VS_AST": "Loạn thị (E_VS_AST)", "E_VS_TY": "Đục thủy tinh thể (E_VS_TY)",
             "occp": "Nghề nghiệp (occp)", "edu": "Học vấn (edu)",
             "E_DES_dg": "Khô mắt chẩn đoán (E_DES_dg)", "E_DES_ds": "Khô mắt triệu chứng (E_DES_ds)",
             "khomat_cd_hoac_tc": "Khô mắt gộp (khomat_cd_hoac_tc)", "khomat_4nhom": "Khô mắt 4 nhóm (khomat_4nhom)",
             "E_PEO": "Từng phẫu thuật mắt (E_PEO)", "E_Q_SUN": "Tiếp xúc nắng (E_Q_SUN)",
             "E_Q_FAM": "Tiền sử gia đình (E_Q_FAM)", "E_Q_EX": "Lần khám mắt gần nhất (E_Q_EX)",
             "incm": "Thu nhập cá nhân (incm)", "ho_incm": "Thu nhập hộ (ho_incm)"}
co_thieu = bang3[bang3["N thiếu"] > 0].sort_values("% thiếu").copy()
co_thieu["Biến"] = co_thieu["Biến"].map(lambda v: TEN_CHART.get(v, v))
fig, ax = plt.subplots(figsize=(8, max(3.5, 0.38 * len(co_thieu) + 1.5)))
mau = [DO if v >= 5 else XAM for v in co_thieu["% thiếu"]]
ax.barh(co_thieu["Biến"], co_thieu["% thiếu"], color=mau)
for i, (v, n) in enumerate(zip(co_thieu["% thiếu"], co_thieu["N thiếu"])):
    ax.text(v + 0.1, i, f"{v:.1f}%  (n = {so(n)})", va="center", fontsize=9)
ax.set_xlim(0, co_thieu["% thiếu"].max() * 1.35)
ax.set_xlabel("Tỷ lệ thiếu dữ liệu (%)")
ax.set_title("Hình 3. Dữ liệu thiếu theo biến (đỏ: từ 5% trở lên)", loc="left")
luu(fig, "hinh3_du_lieu_thieu.png")

# =====================================================================
# HÌNH 4: TỶ LỆ KHÔ MẮT THEO NHÓM TUỔI VÀ GIỚI (3 panel)
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), sharey=True)
x = np.arange(6)
rong = 0.38
tran = 0
ket_qua_tuoi_gioi = []
for ax, (y_col, ten) in zip(axes, KET_CUC):
    for lech, (sex, mau, ten_gioi) in zip((-rong / 2, rong / 2), [(1, XANH, "Nam"), (2, CAM, "Nữ")]):
        gia_tri, duoi, tren = [], [], []
        for k in range(1, 7):
            r = ty_le(df, y_col, (df["sex"] == sex) & (df["nhom_tuoi"] == k))
            gia_tri.append(r["p"]); duoi.append(r["p"] - r["lo"]); tren.append(r["hi"] - r["p"])
            ket_qua_tuoi_gioi.append({"Kết cục": ten, "Giới": ten_gioi, "Nhóm tuổi": NHAN["nhom_tuoi"][k],
                                      "n": r["n"], "Tỷ lệ %": round(r["p"], 1),
                                      "KTC dưới": round(r["lo"], 1), "KTC trên": round(r["hi"], 1)})
        ax.bar(x + lech, gia_tri, rong, color=mau, label=ten_gioi,
               yerr=[duoi, tren], error_kw=dict(ecolor="#333", lw=1, capsize=2))
        for xi, v, t in zip(x + lech, gia_tri, tren):
            ax.text(xi, v + t + 0.6, f"{v:.1f}", ha="center", fontsize=7)
            tran = max(tran, v + t)
    ax.set_xticks(x, nhan_tuoi)
    ax.set_xlabel("Nhóm tuổi (năm)")
    ax.set_title(ten, fontsize=11)
    ax.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Tỷ lệ hiện mắc (%), có trọng số")
axes[0].set_ylim(0, tran * 1.12)
axes[0].legend(frameon=False, loc="upper left")
fig.suptitle("Hình 4. Tỷ lệ khô mắt theo nhóm tuổi và giới", x=0.01, ha="left", fontweight="bold", fontsize=12)
fig.text(0.01, -0.02, NGUON + " Thanh sai số: KTC 95%.", fontsize=8, color="#555")
luu(fig, "hinh4_ty_le_theo_tuoi_gioi.png")
pd.DataFrame(ket_qua_tuoi_gioi).to_csv(os.path.join(THU_MUC_RA, "bang_hinh4_ty_le_tuoi_gioi.csv"),
                                       index=False, encoding="utf-8-sig")

# =====================================================================
# HÌNH 5: 4 NHÓM KHÔ MẮT THEO NHÓM TUỔI (cột chồng 100%)
# =====================================================================
d4 = df[df["khomat_4nhom"].notna()]
hang = [("Tất cả", d4)] + [(NHAN["nhom_tuoi"][k], d4[d4["nhom_tuoi"] == k]) for k in range(1, 7)]
ty = pd.DataFrame({ten: [g.loc[g["khomat_4nhom"] == m, "wt_itvex"].sum() / g["wt_itvex"].sum() * 100
                         for m in NHOM_4] for ten, g in hang}, index=list(NHOM_4.values())).T
mau4 = ["#DDE3EA", "#F4B183", "#9DC3E6", DO]
fig, ax = plt.subplots(figsize=(10, 5))
trai = np.zeros(len(ty))
for cot_ten, mau_c in zip(ty.columns, mau4):
    ax.barh(ty.index, ty[cot_ten], left=trai, color=mau_c, label=cot_ten, edgecolor="white")
    for i, (v, l) in enumerate(zip(ty[cot_ten], trai)):
        if v >= 3:
            ax.text(l + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if mau_c == DO else "#222")
    trai += ty[cot_ten].values
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Tỷ lệ (%), có trọng số")
ax.set_ylabel("Nhóm tuổi (năm)")
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
ax.set_title("Hình 5. Khô mắt: chẩn đoán và triệu chứng chồng lấp nhau thế nào, theo nhóm tuổi", loc="left", fontsize=11)
fig.text(0.01, -0.24, NGUON + " Phần dưới 3% không ghi số (xem Bảng 4).", fontsize=8, color="#555")
luu(fig, "hinh5_nhom_kho_mat_theo_tuoi.png")

# =====================================================================
# HÌNH 6: FOREST PLOT TỪ KẾT QUẢ HỒI QUY (cần chạy buoc2 trước)
# =====================================================================
if os.path.exists(FILE_HOI_QUY):
    hq = pd.read_csv(FILE_HOI_QUY, encoding="utf-8-sig")
    ket_cuc_ds = list(dict.fromkeys(hq["Kết cục"]))
    mau_hang = hq[hq["Kết cục"] == ket_cuc_ds[0]]
    # dựng danh sách hàng: tiêu đề biến + các mức
    hang_y = []                       # (nhãn, là_tiêu_đề, khóa_mức)
    for bien, g in mau_hang.groupby("Biến", sort=False):
        hang_y.append((bien, True, None))
        for muc in g["Mức (so với tham chiếu)"]:
            hang_y.append((muc, False, (bien, muc)))
    n_hang = len(hang_y)
    fig, axes = plt.subplots(1, len(ket_cuc_ds), figsize=(7.2 * len(ket_cuc_ds), 0.36 * n_hang + 2.0), sharey=True)
    axes = np.atleast_1d(axes)
    vi_tri = {i: n_hang - 1 - i for i in range(n_hang)}
    x_thap = min(hq["CI 95% dưới"].min(), 0.5) * 0.85
    x_cao = max(hq["CI 95% trên"].max(), 2) * 1.2
    for ax, kc in zip(axes, ket_cuc_ds):
        sub = hq[hq["Kết cục"] == kc].set_index(["Biến", "Mức (so với tham chiếu)"])
        ax.axvline(1, color="#333", lw=1)
        for i, (nhan, la_tieu_de, khoa) in enumerate(hang_y):
            yy = vi_tri[i]
            if la_tieu_de:
                continue
            r = sub.loc[khoa]
            co_y_nghia = not (r["CI 95% dưới"] <= 1 <= r["CI 95% trên"])
            mau = DO if co_y_nghia else XAM
            ax.plot([r["CI 95% dưới"], r["CI 95% trên"]], [yy, yy], color=mau, lw=1.8)
            ax.plot(r["OR"], yy, "s", color=mau, ms=6)
            ax.text(1.02, yy, f"{r['OR']:.2f} ({r['CI 95% dưới']:.2f}–{r['CI 95% trên']:.2f})",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8)
        ax.set_xscale("log")
        gioi_ten = [0.25, 0.5, 1, 2, 4, 8, 16]
        thap, cao = x_thap, x_cao
        ax.set_xlim(thap, cao)
        ax.set_xticks([t for t in gioi_ten if thap <= t <= cao], [str(t) for t in gioi_ten if thap <= t <= cao])
        ax.minorticks_off()
        ax.set_xlabel("Tỷ số chênh OR (thang log), KTC 95%")
        ax.set_title(kc.replace("Khô mắt - ", "Khô mắt: "), fontsize=11)
        ax.grid(axis="x", color="#E5E5E5", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks([vi_tri[i] for i in range(n_hang)], [("" if t else "   ") + nh for nh, t, _ in hang_y], fontsize=9)
    for lab, (_, la_tieu_de, _) in zip(axes[0].get_yticklabels(), hang_y):
        if la_tieu_de:
            lab.set_fontweight("bold")
    for ax in axes:
        ax.set_ylim(-0.7, n_hang - 0.3)
    fig.suptitle("Hình 6. Các yếu tố liên quan đến khô mắt (hồi quy logistic có thiết kế mẫu)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.text(0.01, -0.01, NGUON + " Đỏ: KTC 95% không chứa 1. Hiệu chỉnh đồng thời các biến trong mô hình.",
             fontsize=8, color="#555")
    fig.subplots_adjust(right=0.9, wspace=0.55)
    luu(fig, "hinh6_forest_plot_hoi_quy.png")
else:
    print("Bỏ qua Hình 6 (forest plot): chưa có ket_qua_hoi_quy_2012.csv. Chạy buoc2_phan_tich_co_trong_so.py trước.")

print(f"\nXong. Mở thư mục: {THU_MUC_RA}")