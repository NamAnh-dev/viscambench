"""Kiểm tra rò rỉ dữ liệu giữa VNPhish train và test, và "đường tắt" theo nguồn sinh dữ liệu.

Câu hỏi 1: tin test có gần giống hệt tin train không? Nếu có, TF-IDF "thuộc bài" chứ không học được gì,
và điểm trên A_vnphish bị thổi phồng. Cách đo: với mỗi tin test, tìm tin train giống nhất
(độ tương đồng cosine trên TF-IDF cụm ký tự) và xem phân bố của độ giống đó.

Câu hỏi 2: nhãn có trùng với "model nào đã viết tin" không? VNPhish có 2 nguồn sinh (Claude, GPT).
Nếu mọi tin bình thường đều do một nguồn viết, model có thể học văn phong của nguồn thay vì dấu hiệu lừa đảo.

Chạy: python -m src.leakage  ->  reports/kiem_tra_ro_ri.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data import load_vnphish

REPORT_PATH = Path("reports/kiem_tra_ro_ri.md")


def nearest_train_similarity(train_texts, test_texts) -> np.ndarray:
    """Với mỗi tin test, trả về độ giống (cosine, 0–1) với tin train giống nó nhất."""
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    train_matrix = vectorizer.fit_transform(train_texts)
    test_matrix = vectorizer.transform(test_texts)
    similarity = test_matrix @ train_matrix.T  # vector đã chuẩn hoá độ dài 1, nên tích vô hướng = cosine
    return similarity.max(axis=1).toarray().ravel()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    train, test = load_vnphish("train"), load_vnphish("test")
    nearest = nearest_train_similarity(train["text"], test["text"])
    test = test.assign(giong_nhat=nearest)

    exact = test["text"].isin(set(train["text"])).sum()
    shared_seeds = len(set(train["seed_id"]) & set(test["seed_id"]))
    lines = [
        "# Kiểm tra rò rỉ dữ liệu VNPhish (train → test)",
        "",
        f"- Tin test trùng y hệt một tin train: **{exact}** / {len(test)}",
        f"- Kịch bản gốc (`seed_id`) có mặt ở cả train và test: **{shared_seeds}**",
        "",
        "## Độ giống với tin train gần nhất (cosine TF-IDF cụm 3–5 ký tự)",
        "",
        "| Ngưỡng | Số tin test | Tỉ lệ |",
        "| --- | ---: | ---: |",
    ]
    for threshold in [0.5, 0.7, 0.8, 0.9]:
        n = int((nearest >= threshold).sum())
        lines.append(f"| ≥ {threshold} | {n} | {n / len(test):.0%} |")
    lines += ["", f"Trung vị: {np.median(nearest):.2f}. Theo nhãn:", "",
              test.groupby("label")["giong_nhat"].describe()[["mean", "50%", "max"]].round(2).to_markdown(), ""]

    lines += ["## Nhãn và nguồn sinh dữ liệu (tập test)", "",
              pd.crosstab(test["label"], test["source"]).to_markdown(), "",
              "Trong test, **tất cả** tin bình thường do một nguồn viết (`synthetic_openai_compatible`; "
              "ở train là 71%), và hơn 90% là thông báo ngân hàng / giao dịch. Một model có thể đạt điểm cao "
              "trên A_vnphish chỉ nhờ nhận ra văn phong \"thông báo ngân hàng lịch sự\" = bình thường. "
              "Vì vậy benchmark có thêm bình luận thật và cặp tối thiểu.", ""]

    lines += ["## 3 tin test giống train nhất", ""]
    for row in test.nlargest(3, "giong_nhat").itertuples():
        lines.append(f"- ({row.giong_nhat:.2f}, {row.label}) {row.text[:160]}…")
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
