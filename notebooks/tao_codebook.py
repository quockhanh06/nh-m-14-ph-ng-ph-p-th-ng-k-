import os
import sys
from datetime import date

import numpy as np
import pandas as pd

THU_MUC = os.path.dirname(os.path.abspath(__file__))
FILE_VAO = sys.argv[1] if len(sys.argv) > 1 else os.path.join(THU_MUC, "du_lieu_kho_mat_phan_tich_2012.csv")
COT_TRONG_SO = "wt_itvex"

# =====================================================================
# MÔ TẢ TỪNG BIẾN  (sửa/bổ sung tại đây)
# Khóa gia_tri: mã -> nhãn. Để None nếu biến liên tục hoặc là mã định danh.
# =====================================================================
THANG_THU_NHAP = {1: "Thấp", 2: "Trung bình thấp", 3: "Trung bình cao", 4: "Cao"}
CO_KHONG = {1: "Có", 0: "Không"}

MO_TA = {
    "ID": dict(
        goc="개인아이디", mo_ta="Mã định danh cá nhân", vai_tro="Định danh", kieu="Chuỗi (định danh)",
        gia_tri=None, doi_tuong="Tất cả", xu_ly="Giữ nguyên",
        ghi_chu="Dùng để ghép với các file khác của KNHANES 2012 (ví dụ HN12_ALL)."),
    "ID_fam": dict(
        goc="가구아이디", mo_ta="Mã định danh hộ gia đình", vai_tro="Định danh", kieu="Chuỗi (định danh)",
        gia_tri=None, doi_tuong="Tất cả", xu_ly="Giữ nguyên",
        ghi_chu="Nhiều người cùng một hộ nên dữ liệu có tương quan trong hộ; thiết kế mẫu (psu) đã xử lý."),
    "region": dict(
        goc="16개 시도", mo_ta="Tỉnh/thành phố nơi sinh sống (16 đơn vị)", vai_tro="Nhân khẩu học",
        kieu="Phân loại (mã số)", doi_tuong="Tất cả", xu_ly="Giữ nguyên",
        gia_tri={1: "Seoul", 2: "Busan", 3: "Daegu", 4: "Incheon", 5: "Gwangju", 6: "Daejeon", 7: "Ulsan",
                 8: "Gyeonggi", 9: "Gangwon", 10: "Chungbuk", 11: "Chungnam", 12: "Jeonbuk",
                 13: "Jeonnam", 14: "Gyeongbuk", 15: "Gyeongnam", 16: "Jeju"},
        ghi_chu="Các mã 8 và 9 ở đây là mã vùng thật (Gyeonggi, Gangwon), không phải mã thiếu dữ liệu."),
    "town_t": dict(
        goc="동/읍면 구분", mo_ta="Khu vực cư trú", vai_tro="Nhân khẩu học", kieu="Phân loại (mã số)",
        gia_tri={1: "Dong (phường, đô thị)", 2: "Eup/Myeon (thị trấn/xã, nông thôn)"},
        doi_tuong="Tất cả", xu_ly="Giữ nguyên", ghi_chu=""),
    "sex": dict(
        goc="성별", mo_ta="Giới tính", vai_tro="Nhân khẩu học", kieu="Phân loại (mã số)",
        gia_tri={1: "Nam", 2: "Nữ"}, doi_tuong="Tất cả", xu_ly="Giữ nguyên", ghi_chu=""),
    "age": dict(
        goc="만나이", mo_ta="Tuổi tính theo năm", vai_tro="Nhân khẩu học", kieu="Liên tục (năm)",
        gia_tri=None, doi_tuong="Tất cả", xu_ly="Giữ nguyên",
        ghi_chu="Tuổi 80 là tuổi trần: gộp mọi người từ 80 tuổi trở lên (quy định ẩn danh của KNHANES). "
                "File này chỉ gồm người từ 19 tuổi trở lên."),
    "incm": dict(
        goc="소득 사분위수(개인)", mo_ta="Nhóm thu nhập cá nhân (tứ phân vị)", vai_tro="Nhân khẩu học",
        kieu="Phân loại thứ bậc", gia_tri=THANG_THU_NHAP, doi_tuong="Tất cả", xu_ly="Giữ nguyên",
        ghi_chu="Có thể trống khi không có thông tin thu nhập."),
    "ho_incm": dict(
        goc="소득 사분위수(가구)", mo_ta="Nhóm thu nhập hộ gia đình (tứ phân vị)", vai_tro="Nhân khẩu học",
        kieu="Phân loại thứ bậc", gia_tri=THANG_THU_NHAP, doi_tuong="Tất cả", xu_ly="Giữ nguyên",
        ghi_chu="Có thể trống khi không có thông tin thu nhập."),
    "edu": dict(
        goc="교육수준 재분류 코드", mo_ta="Trình độ học vấn (phân loại lại)", vai_tro="Nhân khẩu học",
        kieu="Phân loại thứ bậc",
        gia_tri={1: "Tiểu học trở xuống", 2: "Trung học cơ sở", 3: "Trung học phổ thông",
                 4: "Đại học trở lên"},
        doi_tuong="Từ 19 tuổi", xu_ly="Giữ nguyên",
        ghi_chu="Tốt nghiệp tính theo học vấn hiện tại; đang học/nghỉ học tính theo bậc học trước đó. "
                "Thiếu dữ liệu nhiều hơn ở người từ 70 tuổi trở lên."),
    "occp": dict(
        goc="직업재분류 및 실업/비경제활동인구상태 코드", mo_ta="Nhóm nghề nghiệp / tình trạng việc làm",
        vai_tro="Nhân khẩu học", kieu="Phân loại (mã số)",
        gia_tri={1: "Quản lý, chuyên gia và nhân viên liên quan", 2: "Nhân viên văn phòng",
                 3: "Dịch vụ và bán hàng", 4: "Nông, lâm, ngư nghiệp lành nghề",
                 5: "Thợ thủ công, vận hành máy và lắp ráp", 6: "Lao động giản đơn",
                 7: "Không có việc làm (nội trợ, sinh viên...)"},
        doi_tuong="Từ 19 tuổi", xu_ly="Giữ nguyên",
        ghi_chu="Quân nhân không nằm trong phân loại này. Thiếu dữ liệu nhiều hơn ở người từ 70 tuổi trở lên."),
    "kstrata": dict(
        goc="분산추정층", mo_ta="Tầng ước lượng phương sai", vai_tro="Thiết kế mẫu",
        kieu="Mã số (thiết kế mẫu)", gia_tri=None, doi_tuong="Tất cả", xu_ly="Giữ nguyên",
        ghi_chu="Dùng làm biến 'strata' khi phân tích mẫu phức hợp. Không dùng làm biến giải thích."),
    "psu": dict(
        goc="조사구번호", mo_ta="Mã khu điều tra (cụm chọn mẫu sơ cấp, PSU)", vai_tro="Thiết kế mẫu",
        kieu="Chuỗi (định danh)", gia_tri=None, doi_tuong="Tất cả", xu_ly="Giữ nguyên",
        ghi_chu="Dùng làm biến 'cluster' khi phân tích mẫu phức hợp, đi cùng kstrata."),
    "wt_itvex": dict(
        goc="건강설문-검진조사 가중치", mo_ta="Trọng số khảo sát sức khỏe + khám sức khỏe", vai_tro="Thiết kế mẫu",
        kieu="Liên tục (trọng số)", gia_tri=None, doi_tuong="Người tham gia khảo sát và khám",
        xu_ly="Giữ nguyên",
        ghi_chu="Trọng số đúng để phân tích các mục khám mắt năm 2012. Tổng trọng số của file này "
                "xấp xỉ số người trưởng thành đại diện trong dân số."),
    "E_Q_EX": dict(
        goc="설문1: 안과검사 받은시기", mo_ta="Thời điểm khám mắt gần nhất", vai_tro="Câu hỏi khảo sát (mắt)",
        kieu="Phân loại thứ bậc",
        gia_tri={1: "Trong vòng 1 tháng", 2: "Hơn 1 tháng đến 1 năm", 3: "Hơn 1 năm đến 3 năm",
                 4: "Từ 3 năm trở lên", 5: "Chưa bao giờ"},
        doi_tuong="Từ 12 tuổi (mã gốc 8 = dưới 12 tuổi)", xu_ly="Mã gốc 8 và 9 đổi thành trống",
        ghi_chu="Không nên dùng làm yếu tố nguy cơ của khô mắt: người bị khô mắt thường đi khám nhiều hơn "
                "(đảo ngược nhân quả)."),
    "E_Q_SUN": dict(
        goc="설문2: 햇볕 노출평균시간", mo_ta="Thời gian tiếp xúc ánh nắng trung bình mỗi ngày",
        vai_tro="Câu hỏi khảo sát (mắt)", kieu="Phân loại thứ bậc",
        gia_tri={1: "Dưới 2 giờ", 2: "2 đến dưới 5 giờ", 3: "Từ 5 giờ trở lên"},
        doi_tuong="Từ 19 tuổi (mã gốc 8 = dưới 19 tuổi)", xu_ly="Mã gốc 8 và 9 đổi thành trống", ghi_chu=""),
    "E_Q_FAM": dict(
        goc="설문3: 안과 질환 가족력여부", mo_ta="Gia đình có người mắc bệnh về mắt", vai_tro="Câu hỏi khảo sát (mắt)",
        kieu="Nhị phân (0/1)", gia_tri=CO_KHONG, doi_tuong="Từ 12 tuổi (mã gốc 8 = dưới 12 tuổi)",
        xu_ly="Mã gốc 1 = Có giữ nguyên, 2 = Không đổi thành 0; mã 8 và 9 đổi thành trống", ghi_chu=""),
    "E_PEO": dict(
        goc="검진설문: 과거 안과 수술여부", mo_ta="Từng được phẫu thuật mắt", vai_tro="Câu hỏi khảo sát (mắt)",
        kieu="Nhị phân (0/1)", gia_tri=CO_KHONG, doi_tuong="Từ 19 tuổi (mã gốc 8 = dưới 19 tuổi)",
        xu_ly="Mã gốc 2 = Không đổi thành 0; mã 8 và 9 đổi thành trống",
        ghi_chu="Gồm các loại phẫu thuật: glôcôm, đục thủy tinh thể, lác, sụp mi, võng mạc, phẫu thuật "
                "khúc xạ (LASIK...) và khác. Phẫu thuật khúc xạ có thể liên quan trực tiếp đến khô mắt."),
    "E_DES_dg": dict(
        goc="건성안(안구건조증) 의사진단여부", mo_ta="Khô mắt: được bác sĩ chẩn đoán", vai_tro="Kết cục",
        kieu="Nhị phân (0/1)", gia_tri=CO_KHONG, doi_tuong="Từ 19 tuổi (mã gốc 8 = dưới 19 tuổi)",
        xu_ly="Mã gốc 2 = Không đổi thành 0; mã 8 và 9 đổi thành trống",
        ghi_chu="Phụ thuộc việc người đó có đi khám hay không (thiên lệch phát hiện)."),
    "E_DES_ds": dict(
        goc="건성안(안구건조증) 증상경험여부", mo_ta="Khô mắt: có trải qua triệu chứng", vai_tro="Kết cục",
        kieu="Nhị phân (0/1)", gia_tri=CO_KHONG, doi_tuong="Từ 19 tuổi (mã gốc 8 = dưới 19 tuổi)",
        xu_ly="Mã gốc 2 = Không đổi thành 0; mã 8 và 9 đổi thành trống",
        ghi_chu="Tự khai; triệu chứng thỉnh thoảng không tính (theo cách hỏi của khảo sát)."),
    "E_VS_MYO": dict(
        goc="굴절이상(근시) 유병여부", mo_ta="Cận thị (biến do KNHANES tạo)", vai_tro="Bệnh mắt khám được",
        kieu="Nhị phân (0/1)", gia_tri={0: "Không", 1: "Có"}, doi_tuong="Khám thị lực từ 5 tuổi",
        xu_ly="Giữ nguyên 0/1; trống nếu không khám",
        ghi_chu="Ngưỡng định nghĩa không nêu trong hướng dẫn. Cần xem báo cáo KNHANES khi viết phương pháp."),
    "E_VS_HYPER": dict(
        goc="굴절이상(원시) 유병여부", mo_ta="Viễn thị (biến do KNHANES tạo)", vai_tro="Bệnh mắt khám được",
        kieu="Nhị phân (0/1)", gia_tri={0: "Không", 1: "Có"}, doi_tuong="Khám thị lực từ 5 tuổi",
        xu_ly="Giữ nguyên 0/1; trống nếu không khám", ghi_chu="Xem ghi chú của E_VS_MYO."),
    "E_VS_AST": dict(
        goc="굴절이상(난시) 유병여부", mo_ta="Loạn thị (biến do KNHANES tạo)", vai_tro="Bệnh mắt khám được",
        kieu="Nhị phân (0/1)", gia_tri={0: "Không", 1: "Có"}, doi_tuong="Khám thị lực từ 5 tuổi",
        xu_ly="Giữ nguyên 0/1; trống nếu không khám", ghi_chu="Xem ghi chú của E_VS_MYO."),
    "E_VS_TY": dict(
        goc="백내장 유병여부", mo_ta="Đục thủy tinh thể (biến do KNHANES tạo)", vai_tro="Bệnh mắt khám được",
        kieu="Nhị phân (0/1)", gia_tri={0: "Không", 1: "Có"},
        doi_tuong="Từ 19 tuổi (mã gốc 8 = dưới 19 tuổi)", xu_ly="Giữ nguyên 0/1; trống nếu không khám",
        ghi_chu="Khác biến E_VS_TY_C (định nghĩa năm 2009, chỉ xét người có thị lực chỉnh kính tối đa dưới 0,8)."),
    "khomat_cd_hoac_tc": dict(
        goc="(tạo thêm)", mo_ta="Khô mắt gộp: được chẩn đoán HOẶC có triệu chứng", vai_tro="Kết cục (tạo thêm)",
        kieu="Nhị phân (0/1)",
        gia_tri={0: "Không (cả chẩn đoán và triệu chứng đều không)", 1: "Có (chẩn đoán hoặc triệu chứng)"},
        doi_tuong="Từ 19 tuổi", xu_ly="Tạo từ E_DES_dg và E_DES_ds trong buoc1_chot_du_lieu_moi.py",
        ghi_chu="Bằng 1 nếu E_DES_dg = 1 hoặc E_DES_ds = 1; bằng 0 nếu cả hai bằng 0; trống nếu chưa đủ thông tin."),
    "khomat_4nhom": dict(
        goc="(tạo thêm)", mo_ta="Khô mắt chia 4 nhóm", vai_tro="Kết cục (tạo thêm)", kieu="Phân loại (mã số)",
        gia_tri={0: "Không", 1: "Chỉ có triệu chứng", 2: "Chỉ được chẩn đoán",
                 3: "Cả chẩn đoán và triệu chứng"},
        doi_tuong="Từ 19 tuổi", xu_ly="Tạo từ E_DES_dg và E_DES_ds trong buoc1_chot_du_lieu_moi.py",
        ghi_chu="Trống nếu thiếu E_DES_dg hoặc E_DES_ds."),
    "nhom_tuoi": dict(
        goc="(tạo thêm)", mo_ta="Nhóm tuổi (mã số)", vai_tro="Nhân khẩu học (tạo thêm)",
        kieu="Phân loại thứ bậc",
        gia_tri={1: "19-29", 2: "30-39", 3: "40-49", 4: "50-59", 5: "60-69", 6: "70 trở lên"},
        doi_tuong="Từ 19 tuổi", xu_ly="Tạo từ age trong buoc1_chot_du_lieu_moi.py", ghi_chu=""),
    "nhom_tuoi_nhan": dict(
        goc="(tạo thêm)", mo_ta="Nhóm tuổi (nhãn chữ), cùng nội dung với nhom_tuoi",
        vai_tro="Nhân khẩu học (tạo thêm)", kieu="Chuỗi (phân loại)",
        gia_tri={"19-29": "19-29", "30-39": "30-39", "40-49": "40-49", "50-59": "50-59",
                 "60-69": "60-69", "70+": "70 trở lên"},
        doi_tuong="Từ 19 tuổi", xu_ly="Tạo từ age trong buoc1_chot_du_lieu_moi.py",
        ghi_chu="Chỉ để hiển thị bảng; khi chạy mô hình dùng nhom_tuoi."),
}

# =====================================================================
# ĐỌC DỮ LIỆU
# =====================================================================
if not os.path.exists(FILE_VAO):
    raise SystemExit(f"Không tìm thấy file: {FILE_VAO}\nHãy chạy buoc1_chot_du_lieu_moi.py trước.")
df = pd.read_csv(FILE_VAO, encoding="utf-8-sig")
w = df[COT_TRONG_SO] if COT_TRONG_SO in df.columns else pd.Series(np.nan, index=df.index)
print(f"Đã đọc {os.path.basename(FILE_VAO)}: {len(df)} dòng, {df.shape[1]} cột")

chua_co_mo_ta = [c for c in df.columns if c not in MO_TA]
khong_con = [c for c in MO_TA if c not in df.columns]
if chua_co_mo_ta:
    print(f"  CHÚ Ý: {len(chua_co_mo_ta)} cột chưa có mô tả trong MO_TA: {chua_co_mo_ta}")
if khong_con:
    print(f"  Ghi chú: {len(khong_con)} biến có mô tả nhưng không còn trong dữ liệu: {khong_con}")


def tom_tat_ma(gia_tri):
    if not gia_tri:
        return ""
    return "; ".join(f"{k} = {v}" for k, v in gia_tri.items())


def so_dep(x, so_le=2):
    return "" if pd.isna(x) else round(float(x), so_le)


# =====================================================================
# SHEET CODEBOOK (1 dòng / 1 biến)
# =====================================================================
dong = []
for stt, c in enumerate(df.columns, 1):
    s = df[c]
    mt = MO_TA.get(c, {})
    la_so = pd.api.types.is_numeric_dtype(s)
    n_hl = int(s.notna().sum())
    ban_ghi = {
        "STT": stt, "Tên biến": c, "Nhãn gốc KNHANES": mt.get("goc", ""),
        "Mô tả": mt.get("mo_ta", "(chưa có mô tả)"), "Vai trò": mt.get("vai_tro", ""),
        "Kiểu dữ liệu": mt.get("kieu", "Số" if la_so else "Chuỗi"),
        "Mã giá trị": tom_tat_ma(mt.get("gia_tri")),
        "Đối tượng được hỏi/khám": mt.get("doi_tuong", ""),
        "Xử lý dữ liệu": mt.get("xu_ly", ""),
        "N hợp lệ": n_hl, "N thiếu": int(s.isna().sum()), "% thiếu": round(s.isna().mean() * 100, 1),
        "Số giá trị khác nhau": int(s.nunique()),
        "Min": "", "Max": "", "Trung bình": "", "Độ lệch chuẩn": "", "Trung vị": "",
        "Ghi chú": mt.get("ghi_chu", ""),
    }
    if la_so and n_hl:
        ban_ghi.update({"Min": so_dep(s.min()), "Max": so_dep(s.max()), "Trung bình": so_dep(s.mean()),
                        "Độ lệch chuẩn": so_dep(s.std()), "Trung vị": so_dep(s.median())})
    dong.append(ban_ghi)
bang_bien = pd.DataFrame(dong)

# =====================================================================
# SHEET GIÁ TRỊ MÃ (1 dòng / 1 mã của biến phân loại) + kiểm tra mã lạ
# =====================================================================
dong = []
ma_la = []
for c in df.columns:
    gia_tri = MO_TA.get(c, {}).get("gia_tri")
    if not gia_tri:
        continue
    s = df[c]
    hl = s.notna()
    la_so = pd.api.types.is_numeric_dtype(s)
    dem = s[hl].value_counts()
    tong_hl = int(hl.sum())
    tong_w = w[hl].sum() if w.notna().any() else np.nan
    khoa = [float(k) if la_so else str(k) for k in gia_tri]
    thay_ma = list(gia_tri.items())
    # mã quan sát được nhưng chưa có nhãn
    for v in dem.index:
        if v not in khoa:
            thay_ma.append((int(v) if la_so and float(v).is_integer() else v, "(chưa có nhãn)"))
            ma_la.append((c, v))
    for ma, nhan in thay_ma:
        key = float(ma) if la_so else str(ma)
        n = int(dem.get(key, 0))
        pw = (w[hl & (s == key)].sum() / tong_w * 100) if tong_hl and pd.notna(tong_w) and tong_w > 0 else np.nan
        dong.append({"Tên biến": c, "Mã": ma, "Nhãn": nhan, "N": n,
                     "% trong số hợp lệ": round(n / tong_hl * 100, 1) if tong_hl else "",
                     "% có trọng số": so_dep(pw, 1),
                     "Ghi chú": "MÃ LẠ: có trong dữ liệu nhưng chưa có nhãn" if nhan == "(chưa có nhãn)" else ""})
    n_trong = int(s.isna().sum())
    dong.append({"Tên biến": c, "Mã": "(trống)", "Nhãn": "Thiếu dữ liệu", "N": n_trong,
                 "% trong số hợp lệ": f"{n_trong / len(s) * 100:.1f}% tổng số dòng", "% có trọng số": "",
                 "Ghi chú": "Gồm cả mã gốc 'không áp dụng' và 'không trả lời' đã đổi thành trống"})
bang_gia_tri = pd.DataFrame(dong)
if ma_la:
    print(f"  CẢNH BÁO: có mã chưa có nhãn: {ma_la}")

# =====================================================================
# SHEET THÔNG TIN CHUNG
# =====================================================================
tuoi = df["age"] if "age" in df.columns else pd.Series(dtype=float)
chung = [
    ("Tên bộ dữ liệu", "Dữ liệu khô mắt KNHANES 2012 - bản phân tích"),
    ("Nguồn", "Điều tra Sức khỏe và Dinh dưỡng Quốc gia Hàn Quốc (KNHANES) đợt 5, năm thứ 3 (2012), "
              "cơ sở dữ liệu HN12_EYE (Cơ quan Kiểm soát và Phòng ngừa Dịch bệnh Hàn Quốc)"),
    ("File dữ liệu", os.path.basename(FILE_VAO)),
    ("Ngày tạo codebook", date.today().strftime("%d/%m/%Y")),
    ("Số dòng (người)", len(df)),
    ("Số cột (biến)", df.shape[1]),
    ("Khoảng tuổi", f"{tuoi.min():.0f} - {tuoi.max():.0f}" if len(tuoi) else ""),
    ("Tiêu chuẩn chọn mẫu", "Người từ 19 tuổi trở lên (5.990 người, từ 7.444 người trong file thô hn12_eye). "
                            "1.454 người dưới 19 tuổi bị loại vì các câu hỏi khô mắt không áp dụng cho họ."),
    ("Quy ước dữ liệu thiếu", "Ô trống = thiếu dữ liệu. Các mã gốc 'không áp dụng' (8, 88, 888...) và "
                              "'không trả lời / chưa khám' (9, 99, 999...) đã được đổi thành ô trống."),
    ("Quy ước biến Có/Không", "1 = Có, 0 = Không (mã gốc của KNHANES là 1 = Có, 2 = Không)."),
    ("Biến thiết kế mẫu", "kstrata (tầng), psu (cụm), wt_itvex (trọng số). Phải dùng cả ba khi tính tỷ lệ "
                          "hoặc chạy mô hình; không dùng số đếm thô."),
    ("Cách đọc sheet 'Giá trị mã'", "'% trong số hợp lệ' là tỷ lệ chưa trọng số; '% có trọng số' dùng wt_itvex "
                                   "và tính trên số người có giá trị hợp lệ."),
    ("Hạn chế", "Cắt ngang một năm (2012): chỉ nói về mối liên quan, không phải nhân quả. Tuổi bị gộp ở mức 80. "
                "Các cờ cận/viễn/loạn thị/đục thủy tinh thể do KNHANES tạo, ngưỡng định nghĩa không có trong "
                "hướng dẫn."),
]
bang_chung = pd.DataFrame(chung, columns=["Mục", "Nội dung"])

# =====================================================================
# GHI FILE
# =====================================================================
bang_bien.to_csv(os.path.join(THU_MUC, "codebook_bien_2012.csv"), index=False, encoding="utf-8-sig")
bang_gia_tri.to_csv(os.path.join(THU_MUC, "codebook_gia_tri_2012.csv"), index=False, encoding="utf-8-sig")
print("Đã lưu: codebook_bien_2012.csv, codebook_gia_tri_2012.csv")

try:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    duong_dan = os.path.join(THU_MUC, "codebook_2012.xlsx")
    with pd.ExcelWriter(duong_dan, engine="openpyxl") as xw:
        bang_chung.to_excel(xw, sheet_name="Thông tin chung", index=False)
        bang_bien.to_excel(xw, sheet_name="Codebook", index=False)
        bang_gia_tri.to_excel(xw, sheet_name="Giá trị mã", index=False)
        for ten, ws in xw.sheets.items():
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.freeze_panes = "A2"
            for i, col in enumerate(ws.columns, 1):
                do_dai = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, do_dai + 2), 60)
                for c in col[1:]:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
        xw.sheets["Thông tin chung"].column_dimensions["B"].width = 110
    print("Đã lưu: codebook_2012.xlsx")
except ImportError:
    print("Chưa cài openpyxl nên chưa tạo file .xlsx. Gõ vào Terminal:  pip install openpyxl  rồi chạy lại.")
    print("(Hai file CSV ở trên vẫn dùng được, mở bằng Excel.)")

print(f"\nTổng kết: {len(bang_bien)} biến trong codebook, {len(bang_gia_tri)} dòng giá trị mã.")