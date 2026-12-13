import os
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, "tu_dien_bien_hn12_eye.csv")

df_dict = pd.read_csv(csv_path)
df_dict["Nhan_Tieng_Han"] = df_dict["Nhan_Tieng_Han"].apply(
    lambda x: x.encode("latin1").decode("utf-8") if isinstance(x, str) else x
)
df_dict.to_csv(csv_path, index=False, encoding="utf-8-sig")
print("Đã sửa lỗi font tiếng Hàn cho tu_dien_bien_hn12_eye.csv!")