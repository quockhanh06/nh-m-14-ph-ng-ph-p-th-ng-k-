# Phân tích Dịch tễ học và Các yếu tố Liên quan đến Hội chứng Khô mắt (Dry Eye Syndrome) ở Người trưởng thành Hàn Quốc (KNHANES 2012)

Dự án thuộc học phần **Phương pháp Thống kê và Nền tảng Khoa học Dữ liệu Y sinh (Biomedical Statistics and Data Science Foundations)** — **Nhóm 14**.

---

## 1. Mục tiêu dự án (Objectives)
* **Đánh giá tỷ lệ hiện mắc Hội chứng khô mắt:** Ước lượng tỷ lệ hiện mắc Hội chứng khô mắt có trọng số đại diện quần thể người trưởng thành Hàn Quốc ($\ge 19$ tuổi) theo hai tiêu chí: **được bác sĩ chẩn đoán** (`E_DES_dg`) và **có triệu chứng khô mắt thường xuyên** (`E_DES_ds`).
* **Định lượng khoảng trống chẩn đoán (Diagnostic Gap):** Phân tầng 4 kiểu hình phối hợp (`khomat_4nhom`) để xác định tỷ lệ người có triệu chứng khô mắt rõ rệt nhưng chưa từng được bác sĩ chẩn đoán.
* **Xác định yếu tố nguy cơ độc lập:** Đánh giá mối liên quan giữa các yếu tố nhân khẩu học (`sex`, `nhom_tuoi`), kinh tế – xã hội (`edu`, `ho_incm`), phơi nhiễm môi trường (`E_Q_SUN`) và tiền sử nhãn khoa (`E_PEO`, `E_Q_FAM`) với Hội chứng khô mắt thông qua mô hình hồi quy logistic đa biến hiệu chỉnh thiết kế mẫu phức hợp.

---

## 2. Mô tả dữ liệu (Dataset Description)
* **Nguồn gốc:** Khảo sát Kiểm tra Sức khỏe và Dinh dưỡng Quốc gia Hàn Quốc lần thứ V, năm thứ 3 (**KNHANES V-3, 2012**), phân hệ Khám Nhãn khoa (`hn12_eye.sav`) do Cơ quan Kiểm soát và Phòng ngừa Dịch bệnh Hàn Quốc (KDCA) thực hiện.
* **Kích thước mẫu:** Dữ liệu thô gồm **$N = 7.444$ bản ghi** và **$p = 190$ biến số**; sau khi sàng lọc đối tượng trưởng thành ($\ge 19$ tuổi, loại bỏ $1.454$ người $< 19$ tuổi), mẫu phân tích chính thức gồm **$n = 5.990$ người**.
* **Các nhóm biến chính:**
  * *Biến kết cục (Outcomes):* `E_DES_dg` (chẩn đoán của bác sĩ: `1 = Có`, `0 = Không`), `E_DES_ds` (triệu chứng khô mắt: `1 = Có`, `0 = Không`), `khomat_cd_hoac_tc` (kết cục gộp), `khomat_4nhom` (4 nhóm phối hợp chẩn đoán – triệu chứng).
  * *Biến độc lập & hiệp biến (Predictors):* `sex` (giới tính), `age` / `nhom_tuoi` (tuổi & nhóm tuổi), `edu` (trình độ học vấn), `ho_incm` (thu nhập hộ gia đình 4 phân vị), `E_Q_SUN` (thời gian tiếp xúc ánh nắng/ngày), `E_PEO` (tiền sử phẫu thuật mắt), `E_Q_FAM` (tiền sử gia đình bệnh mắt).
  * *Biến thiết kế mẫu phức hợp:* `kstrata` (25 tầng phân tán), `psu` (192 đơn vị lấy mẫu sơ cấp), và `wt_itvex` (trọng số phỏng vấn & khám sức khỏe).
* **Bản quyền & Quyền riêng tư:** Dữ liệu nghiên cứu mở công cộng (Public Use Data) của KDCA phục vụ mục đích nghiên cứu học thuật; toàn bộ thông tin định danh trực tiếp đã được loại bỏ, cá nhân và hộ gia đình được mã hóa (`ID`, `ID_fam`), độ tuổi được gộp trần ở mức `80` theo quy định bảo mật dữ liệu của KNHANES.

---

## 3. Quy trình làm việc & Cấu trúc Kho lưu trữ (Workflow)

### Quy trình xử lý & phân tích dữ liệu (8 bước thực thi)
1. **`notebooks/kiem_tra_du_lieu_tho.py`**: Kiểm toán tự động toàn bộ 190 biến thô từ `data/hn12_eye.sav`, cấu trúc tầng/cụm mẫu phức hợp (`kstrata`, `psu`, `wt_itvex`), phát hiện 140 biến chứa cặp mã đặc biệt (`8/9`, `88/99`, `888/999`, `8888/9999`), 3 biến hằng số, 10 biến khuyết $\ge 50\%$ và 8 biến liên tục có ngoại lai cực đoan; xuất báo cáo `bao_cao_kiem_tra_bien.csv` và `bao_cao_kiem_tra_tong_quan.txt`.
2. **`notebooks/doc_du_lieu.py`**: Đọc tệp SPSS gốc `hn12_eye.sav` ($7.444$ dòng, $190$ cột), khôi phục nhãn tiếng Hàn (CP949) và xuất từ điển biến thô `tu_dien_bien_hn12_eye.csv`.
3. **`notebooks/sua_font_csv.py`**: Chuẩn hóa bảng mã `utf-8-sig` để hiển thị chính xác tiếng Hàn trong `tu_dien_bien_hn12_eye.csv`.
4. **`notebooks/lam_sach_du_lieu.py`**: Lọc 26 biến cốt lõi, sàng lọc đối tượng trưởng thành ($\ge 19$ tuổi, $n = 5.990$), chuyển các mã khuyết đặc thù KNHANES (`8`, `9`, `88`, `99`) thành `NaN` và xuất `du_lieu_kho_mat_sach_2012.csv`.
5. **`notebooks/chot_du_lieu_moi.py`**: Loại bỏ cột rỗng/hằng số, mã hóa lại biến nhị phân (`1 = Có, 2 = Không` $\rightarrow$ `1 = Có, 0 = Không`), tạo các biến phân tích (`khomat_cd_hoac_tc`, `khomat_4nhom`, `nhom_tuoi`, nhãn tiếng Việt) và xuất `du_lieu_kho_mat_phan_tich_2012.csv`.
6. **`notebooks/tao_codebook.py`**: Tự động tạo bộ từ điển dữ liệu hoàn chỉnh gồm 3 bảng (`Thông tin chung`, `Codebook`, `Giá trị mã`), xuất ra `codebook_bien_2012.csv`, `codebook_gia_tri_2012.csv` và `codebook_2012.xlsx`.
7. **`notebooks/phan_tich_co_trong_so.py`**: Tính tỷ lệ hiện mắc hiệu chỉnh mẫu phức hợp (`ket_qua_ty_le_2012.csv`) và chạy hồi quy logistic đa biến có trọng số (`df = 167`), xuất kết quả ra `ket_qua_hoi_quy_2012.csv`.
8. **`notebooks/bang_bieu_do_thi.py`**: Tính tỷ lệ có trọng số theo thiết kế mẫu phức hợp (`kstrata`, `psu`, `wt_itvex`), xuất 5 bảng thống kê mô tả (`bang1`–`bang5`, `bang_bieu_2012.xlsx`) và bộ biểu đồ trực quan hóa (`hinh1`–`hinh6`) vào thư mục `bang_bieu_do_thi/`.

### Cấu trúc thư mục chuẩn (7 thư mục)
* `docs/`: Chứa 8 biểu mẫu thiết kế nghiên cứu (`01_CLINICAL_QUESTION_TEMPLATE.md` đến `08_PROJECT_REFLECTION_TEMPLATE.md`) và `AI_USAGE_DECLARATION.md`.
* `data/`: Chứa dữ liệu gốc/đã làm sạch (`hn12_eye.sav`, `du_lieu_kho_mat_sach_2012.csv`, `du_lieu_kho_mat_phan_tich_2012.csv`), bộ từ điển dữ liệu (`codebook_2012.xlsx`, `codebook_bien_2012.csv`, `codebook_gia_tri_2012.csv`, `tu_dien_bien_hn12_eye.csv`) và báo cáo kiểm toán (`bao_cao_kiem_tra_bien.csv`).
* `notebooks/`: Chứa 8 tệp mã nguồn Python thực thi quy trình kiểm toán, xử lý dữ liệu, tạo codebook, xuất bảng biểu và phân tích hồi quy.
* `prompts/`: Lưu trữ lịch sử các prompt đã sử dụng với AI kèm lý do sử dụng.
* `claims/`: Sổ đăng ký tuyên bố khoa học (`CLAIM_REGISTER.md`) gắn kết luận với bằng chứng thống kê.
* `reports/`: Báo cáo tổng kết cuối kỳ, các bảng kết quả (`bang1`–`bang5`, `bang_bieu_2012.xlsx`, `ket_qua_ty_le_2012.csv`, `ket_qua_hoi_quy_2012.csv`) và bộ 6 biểu đồ trực quan hóa (`hinh1`–`hinh6`).
* `releases/`: Các gói phát hành chính thức (`v1.0.0`) kèm mã nguồn đóng băng.

---

## 4. Hướng dẫn cài đặt & Thực thi (Setup Instructions)

### Yêu cầu môi trường
* **Ngôn ngữ:** Python 3.10+
* **Thư viện:** `pandas`, `numpy`, `pyreadstat`, `scipy`, `matplotlib`, `openpyxl` (chi tiết trong tệp `requirements.txt`).

### Các bước chạy lại toàn bộ phân tích
*(Lưu ý: Đặt tệp dữ liệu gốc `hn12_eye.sav` vào thư mục `data/` cho bước 1 và đồng thời vào thư mục `notebooks/` cho các bước đọc/làm sạch dữ liệu phía sau).*

```bash
# 1. Tải kho lưu trữ về máy
git clone [https://github.com/quockhanh06/nh-m-14-ph-ng-ph-p-th-ng-k-.git](https://github.com/quockhanh06/nh-m-14-ph-ng-ph-p-th-ng-k-.git)
cd nh-m-14-ph-ng-ph-p-th-ng-k-

# 2. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 3. Chạy tuần tự 8 kịch bản kiểm toán, xử lý, tạo codebook, xuất bảng biểu và phân tích thống kê
python notebooks/kiem_tra_du_lieu_tho.py data/hn12_eye.sav
python notebooks/doc_du_lieu.py
python notebooks/sua_font_csv.py
python notebooks/lam_sach_du_lieu.py
python notebooks/chot_du_lieu_moi.py
python notebooks/tao_codebook.py
python notebooks/phan_tich_co_trong_so.py
python notebooks/bang_bieu_do_thi.py
