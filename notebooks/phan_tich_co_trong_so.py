import os
import math
import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:          # không có scipy vẫn chạy, dùng xấp xỉ chuẩn
    stats = None

THU_MUC = os.path.dirname(os.path.abspath(__file__))
FILE_VAO = os.path.join(THU_MUC, "du_lieu_kho_mat_phan_tich_2012.csv")

# =====================================================================
# CẤU HÌNH - bạn có thể sửa phần này
# =====================================================================
KET_CUC = ["E_DES_dg", "E_DES_ds", "khomat_cd_hoac_tc"]   # biến kết cục để tính tỷ lệ
KET_CUC_HOI_QUY = ["E_DES_dg", "E_DES_ds"]                # biến kết cục chạy hồi quy

# Biến giải thích (phân loại) và mức tham chiếu.
# LƯU Ý: KHÔNG đưa E_Q_EX (lần khám mắt gần nhất) làm yếu tố nguy cơ -
#        người bị khô mắt đi khám nhiều hơn nên sẽ bị đảo ngược nhân quả.
BIEN_PHAN_LOAI = ["sex", "nhom_tuoi", "edu", "ho_incm", "E_Q_SUN", "E_PEO", "E_Q_FAM"]
THAM_CHIEU = {"sex": 1, "nhom_tuoi": 1, "edu": 1, "ho_incm": 1,
              "E_Q_SUN": 1, "E_PEO": 0, "E_Q_FAM": 0}
# Muốn thêm: "E_VS_MYO" (cận thị), "town_t" (nông thôn/thành thị), "occp"... rồi
# thêm mức tham chiếu tương ứng vào THAM_CHIEU (không thêm thì lấy mức nhỏ nhất).

TEN_BIEN = {
    "sex": "Giới", "nhom_tuoi": "Nhóm tuổi", "edu": "Học vấn",
    "ho_incm": "Thu nhập hộ", "E_Q_SUN": "Tiếp xúc nắng/ngày",
    "E_PEO": "Từng phẫu thuật mắt", "E_Q_FAM": "Tiền sử gia đình bệnh mắt",
    "E_VS_MYO": "Cận thị", "town_t": "Khu vực", "occp": "Nghề nghiệp",
}
NHAN = {
    "sex": {1: "Nam", 2: "Nữ"},
    "nhom_tuoi": {1: "19-29", 2: "30-39", 3: "40-49", 4: "50-59", 5: "60-69", 6: "70+"},
    "edu": {1: "Tiểu học trở xuống", 2: "THCS", 3: "THPT", 4: "Đại học trở lên"},
    "ho_incm": {1: "Thấp", 2: "Trung bình thấp", 3: "Trung bình cao", 4: "Cao"},
    "E_Q_SUN": {1: "<2 giờ", 2: "2-5 giờ", 3: ">=5 giờ"},
    "E_PEO": {0: "Không", 1: "Có"},
    "E_Q_FAM": {0: "Không", 1: "Có"},
    "E_VS_MYO": {0: "Không", 1: "Có"},
    "town_t": {1: "Thành thị (dong)", 2: "Nông thôn (eup/myeon)"},
}
TEN_KET_CUC = {
    "E_DES_dg": "Khô mắt - bác sĩ chẩn đoán",
    "E_DES_ds": "Khô mắt - có triệu chứng",
    "khomat_cd_hoac_tc": "Khô mắt - chẩn đoán HOẶC triệu chứng",
}

# =====================================================================
# ĐỌC DỮ LIỆU VÀ THIẾT KẾ MẪU
# =====================================================================
df = pd.read_csv(FILE_VAO, encoding="utf-8-sig")
df["_cum"] = df["kstrata"].astype(int).astype(str) + "_" + df["psu"].astype(str)

N_TANG = df["kstrata"].nunique()
N_CUM = df["_cum"].nunique()
BAC_TU_DO = N_CUM - N_TANG
print(f"Dữ liệu: {len(df)} người | {N_TANG} tầng | {N_CUM} cụm | bậc tự do thiết kế = {BAC_TU_DO}\n")


def t_toi_han(bac):
    return stats.t.ppf(0.975, bac) if stats else 1.96


def gia_tri_p(t, bac):
    if stats:
        return float(2 * stats.t.sf(abs(t), bac))
    return math.erfc(abs(t) / math.sqrt(2))


def ma_tran_b(U, tang, cum):
    """Phương sai tuyến tính hóa: cộng điểm số theo cụm, rồi tính biến thiên giữa các cụm trong từng tầng."""
    U = np.asarray(U, dtype=float)
    if U.ndim == 1:
        U = U[:, None]
    p = U.shape[1]
    tmp = pd.DataFrame(U, columns=list(range(p)))
    tmp["tang"] = np.asarray(tang)
    tmp["cum"] = np.asarray(cum)
    tong_cum = tmp.groupby(["tang", "cum"])[list(range(p))].sum()
    B = np.zeros((p, p))
    for _, g in tong_cum.groupby(level=0):
        n_h = len(g)
        if n_h < 2:
            continue                      # tầng chỉ có 1 cụm: bỏ qua
        z = g.values - g.values.mean(axis=0)
        B += n_h / (n_h - 1) * (z.T @ z)
    return B


# =====================================================================
# 1. TỶ LỆ HIỆN MẮC CÓ TRỌNG SỐ (CI theo thang logit, giống Stata)
# =====================================================================
def ty_le(d, y, mask=None):
    if mask is None:
        mask = pd.Series(True, index=d.index)
    dung = (d[y].notna() & mask).astype(float)
    yy = d[y].fillna(0.0)
    W = d["wt_itvex"] * dung
    tong = W.sum()
    if tong == 0:
        return dict(ty_le=np.nan, ci_duoi=np.nan, ci_tren=np.nan, n=0, chua_trong_so=np.nan)
    p = float((W * yy).sum() / tong)
    z = W * (yy - p) / tong
    se = math.sqrt(ma_tran_b(z.values, d["kstrata"], d["_cum"])[0, 0])
    t = t_toi_han(BAC_TU_DO)
    if 0 < p < 1:
        se_logit = se / (p * (1 - p))
        logit = math.log(p / (1 - p))
        duoi = 1 / (1 + math.exp(-(logit - t * se_logit)))
        tren = 1 / (1 + math.exp(-(logit + t * se_logit)))
    else:
        duoi = tren = p
    n = int(dung.sum())
    chua_ts = float(d.loc[dung > 0, y].mean() * 100)
    return dict(ty_le=p * 100, ci_duoi=duoi * 100, ci_tren=tren * 100, n=n, chua_trong_so=chua_ts)


nhom_phan_tich = [("Tất cả", None, None)]
nhom_phan_tich += [("Giới", "sex", k) for k in NHAN["sex"]]
nhom_phan_tich += [("Nhóm tuổi", "nhom_tuoi", k) for k in NHAN["nhom_tuoi"]]

dong = []
for y in KET_CUC:
    for ten_nhom, cot, ma in nhom_phan_tich:
        mask = None if cot is None else (df[cot] == ma)
        r = ty_le(df, y, mask)
        nhan = "Tất cả" if cot is None else f"{ten_nhom}: {NHAN[cot][ma]}"
        dong.append({"Kết cục": TEN_KET_CUC[y], "Nhóm": nhan, "n": r["n"],
                     "Tỷ lệ có trọng số (%)": round(r["ty_le"], 1),
                     "CI 95% dưới": round(r["ci_duoi"], 1),
                     "CI 95% trên": round(r["ci_tren"], 1),
                     "Tỷ lệ chưa trọng số (%)": round(r["chua_trong_so"], 1)})
bang_ty_le = pd.DataFrame(dong)

print("=" * 90)
print("TỶ LỆ HIỆN MẮC KHÔ MẮT Ở NGƯỜI TỪ 19 TUỔI (có trọng số, thiết kế mẫu phức hợp)")
print("=" * 90)
for y in KET_CUC:
    print(f"\n>>> {TEN_KET_CUC[y]}")
    print(bang_ty_le[bang_ty_le["Kết cục"] == TEN_KET_CUC[y]].drop(columns="Kết cục").to_string(index=False))
bang_ty_le.to_csv(os.path.join(THU_MUC, "ket_qua_ty_le_2012.csv"), index=False, encoding="utf-8-sig")


# =====================================================================
# 2. HỒI QUY LOGISTIC CÓ THIẾT KẾ MẪU
# =====================================================================
def hoi_quy_logistic(d, y, bien_pl, tham_chieu):
    cot = [y] + list(bien_pl)
    dung = d[cot].notna().all(axis=1)          # dòng đủ dữ liệu cho mô hình này

    cot_x = [pd.Series(1.0, index=d.index, name="const")]
    mo_ta = [("const", "", "")]
    for c in bien_pl:
        muc = sorted(d.loc[dung, c].unique())
        ref = tham_chieu.get(c, muc[0])
        for m in muc:
            if m == ref:
                continue
            ten = f"{c}={m}"
            cot_x.append((d[c] == m).astype(float).rename(ten))
            nhan_m = NHAN.get(c, {}).get(m, m)
            nhan_r = NHAN.get(c, {}).get(ref, ref)
            mo_ta.append((ten, TEN_BIEN.get(c, c), f"{nhan_m}  (so với {nhan_r})"))
    X = pd.concat(cot_x, axis=1).where(dung, 0.0)   # dòng không dùng: X=0, trọng số=0

    w = (d["wt_itvex"] * dung).values
    yv = d[y].fillna(0.0).values
    Xv = X.values
    beta = np.zeros(Xv.shape[1])
    for _ in range(100):                           # IRLS (Newton-Raphson)
        mu = 1 / (1 + np.exp(-(Xv @ beta)))
        A = Xv.T @ (Xv * (w * mu * (1 - mu))[:, None])
        g = Xv.T @ (w * (yv - mu))
        buoc = np.linalg.solve(A, g)
        beta += buoc
        if np.max(np.abs(buoc)) < 1e-10:
            break
    mu = 1 / (1 + np.exp(-(Xv @ beta)))
    A = Xv.T @ (Xv * (w * mu * (1 - mu))[:, None])
    U = Xv * (w * (yv - mu))[:, None]
    B = ma_tran_b(U, d["kstrata"], d["_cum"])
    Ainv = np.linalg.inv(A)
    V = Ainv @ B @ Ainv
    se = np.sqrt(np.diag(V))
    t_crit = t_toi_han(BAC_TU_DO)

    kq = []
    for i, (ten, bien, nhan_muc) in enumerate(mo_ta):
        if ten == "const":
            continue
        t_stat = beta[i] / se[i]
        kq.append({"Biến": bien, "Mức (so với tham chiếu)": nhan_muc,
                   "OR": round(math.exp(beta[i]), 2),
                   "CI 95% dưới": round(math.exp(beta[i] - t_crit * se[i]), 2),
                   "CI 95% trên": round(math.exp(beta[i] + t_crit * se[i]), 2),
                   "p": gia_tri_p(t_stat, BAC_TU_DO)})
    return pd.DataFrame(kq), int(dung.sum())


print("\n" + "=" * 90)
print("HỒI QUY LOGISTIC CÓ THIẾT KẾ MẪU (OR hiệu chỉnh)")
print("=" * 90)
tat_ca = []
for y in KET_CUC_HOI_QUY:
    bang, n_dung = hoi_quy_logistic(df, y, BIEN_PHAN_LOAI, THAM_CHIEU)
    print(f"\n>>> {TEN_KET_CUC[y]}   (n dùng trong mô hình = {n_dung} / {len(df)})")
    hien_thi = bang.copy()
    hien_thi["p"] = hien_thi["p"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    print(hien_thi.to_string(index=False))
    bang.insert(0, "Kết cục", TEN_KET_CUC[y])
    tat_ca.append(bang)
pd.concat(tat_ca).to_csv(os.path.join(THU_MUC, "ket_qua_hoi_quy_2012.csv"),
                         index=False, encoding="utf-8-sig")

print("\nLưu ý khi diễn giải:")
print(" - Đây là dữ liệu cắt ngang: chỉ nói về MỐI LIÊN QUAN, không phải nhân quả.")
print(" - E_DES_dg phụ thuộc việc người đó có đi khám không (thiên lệch phát hiện).")
print(" - E_PEO gồm cả phẫu thuật khúc xạ (LASIK...) nên có thể liên quan trực tiếp đến khô mắt.")
print(" - Chưa có hút thuốc, BMI, đái tháo đường, trầm cảm...: cần ghép thêm HN12_ALL theo ID.")
print("\nĐã lưu: ket_qua_ty_le_2012.csv, ket_qua_hoi_quy_2012.csv")