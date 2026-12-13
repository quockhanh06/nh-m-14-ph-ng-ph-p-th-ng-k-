import os
import pyreadstat
import pandas as pd

# Tự động lấy đúng thư mục chứa file doc_du_lieu.py hiện tại
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "hn12_eye.sav")

# Đọc bằng encoding='latin1' để tránh xung đột byte
df, meta = pyreadstat.read_sav(file_path, encoding="latin1")

# Hàm khôi phục chữ tiếng Hàn gốc (CP949)
def fix_korean(text):
    if isinstance(text, str):
        try:
            return text.encode("latin1").decode("cp949")
        except Exception:
            return text
    return text

clean_labels = [fix_korean(lbl) for lbl in meta.column_labels]
clean_val_labels = {
    col: {k: fix_korean(v) for k, v in vals.items()}
    for col, vals in meta.variable_value_labels.items()
}

print(f"Đọc thành công! Kích thước dữ liệu: {df.shape[0]} dòng, {df.shape[1]} cột")
print(df[["ID", "year", "sex", "age", "E_DES_dg", "E_DES_ds"]].head())

# Xuất từ điển 185 biến ra file CSV cùng thư mục
out_csv = os.path.join(current_dir, "tu_dien_bien_hn12_eye.csv")
codebook = pd.DataFrame({
    "Ten_Bien": meta.column_names,
    "Nhan_Tieng_Han": clean_labels,
    "Nhan_Gia_Tri": [clean_val_labels.get(col, "") for col in meta.column_names]
})
codebook.to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Đã xuất file tu_dien_bien_hn12_eye.csv thành công!")