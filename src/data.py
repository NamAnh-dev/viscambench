"""Đọc dữ liệu cho benchmark.

Ba nguồn:
    VNPhish (Hugging Face: wikiepeidia/vnphish-dataset, giấy phép CC BY-NC 4.0)
        Tin nhắn tiếng Việt do LLM viết dựa trên cảnh báo lừa đảo thật. 4 nhãn:
        bank_impersonation, task_scam, zalo_social_engineering, benign.
        Mỗi tin có sẵn `suspicious_spans`: đoạn chữ làm bằng chứng (dùng làm "bằng chứng vàng").
    ViSpamReviews (Hugging Face: visolex/ViSpamReviews)
        Bình luận mua sắm THẬT. Chỉ lấy bình luận bình thường (Label = 0) để đo báo nhầm trên văn bản thật.
    Cặp tối thiểu (data/cap_toi_thieu.jsonl, tự viết)
        Mỗi cặp gồm 2 tin chỉ khác 1 chi tiết quyết định (ví dụ: link chính thức / link giả).
        Cột kiem_tra_2: ý kiến của người kiểm tra thứ hai (ChatGPT): dong_y, da_sua, khac_nhieu_chi_tiet,
        hoặc nhan_mo_ho (tin "lừa đảo" chưa đủ chắc chắn; báo cáo có thêm kết quả khi bỏ các cặp này).

Mọi hàm trả về DataFrame có ít nhất 3 cột: item_id, text, is_scam (1 = lừa đảo, 0 = bình thường).
"""

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
VNPHISH_DIR = DATA_DIR / "raw" / "vnphish"
REVIEWS_PATH = DATA_DIR / "raw" / "visolex_spam" / "ViSpamReviews.csv"
PAIRS_PATH = DATA_DIR / "cap_toi_thieu.jsonl"

SCAM_LABELS = ["bank_impersonation", "task_scam", "zalo_social_engineering"]


def load_vnphish(split: str, folder: Path = VNPHISH_DIR) -> pd.DataFrame:
    """Đọc một phần (train / validation / test) của VNPhish.

    item_id giữ số thứ tự dòng trong file gốc (vnphish-test-0, vnphish-test-1, ...)
    để đối chiếu ngược lại được.
    """
    path = folder / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}. Chạy: python -m src.download_data")
    df = pd.read_json(path, lines=True)
    df.insert(0, "item_id", [f"vnphish-{split}-{i}" for i in range(len(df))])
    df["is_scam"] = (df["label"] != "benign").astype(int)
    return df


def load_real_reviews(n: int = 100, seed: int = 42, path: Path = REVIEWS_PATH) -> pd.DataFrame:
    """Lấy ngẫu nhiên n bình luận mua sắm thật, bình thường, ở phần test của ViSpamReviews.

    Bỏ bình luận quá ngắn (< 30 ký tự, kiểu "ok") vì gần như không có thông tin để kiểm tra.
    """
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}. Chạy: python -m src.download_data")
    df = pd.read_csv(path)
    keep = (df["type"] == "test") & (df["Label"] == 0) & df["Comment"].str.len().between(30, 400)
    sample = df[keep].sample(n=n, random_state=seed)
    return pd.DataFrame({
        "item_id": [f"review-{i}" for i in sample["index"]],
        "text": sample["Comment"].str.strip().to_numpy(),
        "label": "benign",
        "is_scam": 0,
    })


def load_pairs(path: Path = PAIRS_PATH) -> pd.DataFrame:
    """Đọc cặp tối thiểu, trải phẳng thành 2 dòng mỗi cặp (một tin lừa đảo, một tin bình thường)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            pair = json.loads(line)
            for kind, is_scam in [("lua_dao", 1), ("binh_thuong", 0)]:
                rows.append({
                    "item_id": f"pair-{pair['pair_id']}-{kind}",
                    "pair_id": pair["pair_id"],
                    "category": pair["category"],
                    "decisive_detail": pair["decisive_detail"],
                    "kiem_tra_2": pair.get("kiem_tra_2", ""),
                    "text": pair[kind],
                    "is_scam": is_scam,
                })
    return pd.DataFrame(rows)
