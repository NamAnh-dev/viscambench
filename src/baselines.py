"""Hai mốc so sánh không dùng LLM. Cả hai trả về câu trả lời cùng dạng với LLM để chấm chung một cách.

    KeywordRules   đếm dấu hiệu lừa đảo bằng từ khoá (không cần học)
    TfidfBaseline  TF-IDF theo cụm ký tự + Logistic Regression, học trên VNPhish train

Hai mốc này không trả "khong_chac" và không giải thích được (riêng luật từ khoá có trích từ khoá khớp).
"""

import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.perturb import remove_accents

# Mỗi dấu hiệu: (tên, biểu thức tìm trên chữ đã bỏ dấu, viết thường)
SIGNALS = [
    ("otp_mat_khau", r"\botp\b|ma xac (nhan|thuc)|mat khau|ma pin|\bcvv\b|so the"),
    ("link_la", r"https?://|\b[\w-]+\.(com|net|vn|online|site|xyz|top|apk)\b"),
    ("chuyen_tien", r"chuyen (khoan|tien)|nap tien|\bstk\b|so tai khoan"),
    ("phi_truoc", r"\bphi\b|dat coc|tien coc|ung truoc"),
    # Không dùng chữ "ngay" đứng riêng: bỏ dấu thì "ngày" (hôm nay) cũng thành "ngay" (lập tức)
    ("hoi_thuc", r"ngay lap tuc|xac nhan ngay|\bgap\b|khan cap|trong \d+ ?(phut|gio)|vinh vien|bi khoa|tam khoa"),
    ("nhiem_vu", r"nhiem vu|hoa hong|viec nhe|luong cao|cong tac vien|\bctv\b"),
    ("trung_thuong", r"trung thuong|trung giai|qua tang|nhan thuong"),
]


class KeywordRules:
    """Luật đơn giản: mỗi dấu hiệu khớp cộng 1 điểm; từ 2 điểm trở lên thì kết luận lừa đảo."""

    name = "tu_khoa"

    def predict(self, text: str) -> dict:
        # Chuẩn hoá NFC (mỗi chữ có dấu là 1 ký tự) để bỏ dấu không làm đổi độ dài chuỗi:
        # vị trí tìm thấy trên chữ không dấu cũng là vị trí trên tin gốc.
        text = unicodedata.normalize("NFC", text)
        plain = remove_accents(text).lower()
        hits = []
        for _name, pattern in SIGNALS:
            match = re.search(pattern, plain)
            if match:
                # trích lại đúng đoạn đó trong tin gốc (có dấu) làm bằng chứng
                hits.append(text[match.start():match.end()])
        score = len(hits)
        return {
            "ket_luan": "lua_dao" if score >= 2 else "binh_thuong",
            "loai": "",
            "xac_suat_lua_dao": min(100.0, score * 100 / 3),
            "bang_chung": hits[:2],
        }


class TfidfBaseline:
    """TF-IDF theo cụm 2–5 ký tự + Logistic Regression.

    Cụm ký tự (thay vì cả từ) chịu được lỗi chính tả và tin không dấu tốt hơn.
    Đây là cách Scam Hunter dùng; ở đây chỉ phân loại 2 lớp: lừa đảo / bình thường.
    """

    name = "tfidf"

    def __init__(self):
        self.pipeline = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=2000),
        )

    def fit(self, texts, labels) -> "TfidfBaseline":
        self.pipeline.fit(list(texts), np.asarray(labels))
        return self

    def predict(self, text: str) -> dict:
        p_scam = float(self.pipeline.predict_proba([text])[0, 1])
        return {
            "ket_luan": "lua_dao" if p_scam >= 0.5 else "binh_thuong",
            "loai": "",
            "xac_suat_lua_dao": round(p_scam * 100, 1),
            "bang_chung": [],
        }
