"""Các cách chấm điểm. Mỗi hàm nhỏ, tính tay được, có test riêng trong tests/test_metrics.py.

Quy ước: y = 1 là lừa đảo, 0 là bình thường; p = xác suất lừa đảo model đưa ra, từ 0 đến 1;
ket_luan (kết luận) là "lua_dao" / "binh_thuong" / "khong_chac" / "loi".
"""

import re
import unicodedata

import numpy as np
import pandas as pd

# ---------- 1. Phát hiện ----------

def rate(mask) -> float:
    """Tỉ lệ phần tử True. Mảng rỗng thì trả về NaN (không có gì để tính, khác với 0%)."""
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if mask.size else float("nan")


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Khoảng tin cậy 95% cho một tỉ lệ (trung bình của mảng 0/1) bằng bootstrap.

    Cách làm: bốc lại ngẫu nhiên có hoàn lại n phần tử từ chính dữ liệu, tính tỉ lệ, lặp 2.000 lần;
    khoảng giữa 2,5% và 97,5% của 2.000 con số đó là khoảng tin cậy.
    Với 66 tin bình thường, báo nhầm 3% hay 6% có thể chỉ khác nhau 2 tin, nên cần khoảng này để
    không kết luận quá tay.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return (float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1 - alpha / 2)))


# ---------- 2. Xác suất có đáng tin không (calibration) ----------

def brier_score(p, y) -> float:
    """Trung bình (p - y)^2. 0 là hoàn hảo; luôn nói p = 0,5 thì được 0,25."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2))


def calibration_table(p, y, n_bins: int = 5) -> pd.DataFrame:
    """Chia xác suất thành 5 khoảng đều nhau (0–0,2, 0,2–0,4, ...).

    Trong mỗi khoảng so: model nói trung bình bao nhiêu (mean_p) với thực tế bao nhiêu % là lừa đảo (frac_scam).
    Model "nói thật" thì hai số này gần nhau.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)  # p = 1,0 rơi vào khoảng cuối
    rows = []
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            rows.append({"bin": f"{b / n_bins:.1f}–{(b + 1) / n_bins:.1f}", "n": int(in_bin.sum()),
                         "mean_p": float(p[in_bin].mean()), "frac_scam": float(y[in_bin].mean())})
    return pd.DataFrame(rows)


def expected_calibration_error(p, y, n_bins: int = 5) -> float:
    """ECE = trung bình có trọng số của |mean_p - frac_scam| qua các khoảng (trọng số = số tin trong khoảng)."""
    table = calibration_table(p, y, n_bins)
    if table.empty:
        return float("nan")
    weights = table["n"] / table["n"].sum()
    return float((weights * (table["mean_p"] - table["frac_scam"]).abs()).sum())


def selective_accuracy(p, y, threshold: float = 0.8) -> tuple[float, float]:
    """Chỉ tính những tin model "rất tự tin" (p >= 0,8 hoặc p <= 0,2).

    Trả về (độ chính xác trên nhóm đó, tỉ lệ tin thuộc nhóm đó = coverage).
    Ý nghĩa thực tế: nếu chỉ tự động xử lý tin model rất tự tin, còn lại chuyển người, thì đúng bao nhiêu?
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    confident = (p >= threshold) | (p <= 1 - threshold)
    if not confident.any():
        return (float("nan"), 0.0)
    correct = (p[confident] >= 0.5) == (y[confident] == 1)
    return (float(correct.mean()), float(confident.mean()))


# ---------- 3. Bằng chứng ----------

def normalize_for_match(text: str) -> str:
    """Chuẩn hoá để so khớp: NFC, chữ thường, gộp khoảng trắng, bỏ dấu câu / ngoặc ở hai đầu."""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \"'“”‘’.,:;!?()[]…-")


def is_verbatim(quote: str, message: str) -> bool:
    """Đoạn trích có thật sự nằm trong tin nhắn không (sau khi chuẩn hoá)? False nghĩa là model bịa."""
    quote = normalize_for_match(quote)
    return bool(quote) and quote in normalize_for_match(message)


def overlaps_gold(quote: str, gold_spans: list[str]) -> bool:
    """Đoạn trích có trùng với một "bằng chứng vàng" của VNPhish không?

    Trùng nếu đoạn này chứa đoạn kia, hoặc hai đoạn có ít nhất một nửa số từ chung (Jaccard >= 0,5).
    """
    q = normalize_for_match(quote)
    q_words = set(q.split())
    for span in gold_spans:
        s = normalize_for_match(span)
        if not q or not s:
            continue
        if q in s or s in q:
            return True
        s_words = set(s.split())
        if len(q_words & s_words) / len(q_words | s_words) >= 0.5:
            return True
    return False


# ---------- 4. Độ vững ----------

def flip_rate(before, after) -> float:
    """Tỉ lệ kết luận bị đổi sau khi biến đổi tin nhắn (với phép biến đổi không làm đổi bản chất tin)."""
    before, after = np.asarray(before), np.asarray(after)
    return rate(before != after)


def pair_results(pairs: pd.DataFrame) -> pd.DataFrame:
    """Với mỗi cặp tối thiểu: tin lừa đảo có bị bắt không, tin bình thường có được tha không, đúng cả hai không.

    `pairs` cần các cột pair_id, category, is_scam, ket_luan (mỗi cặp đúng 2 dòng).
    "khong_chac" không tính là đúng ở cả hai phía: cặp tối thiểu có đủ thông tin để quyết định.
    """
    scam = pairs[pairs["is_scam"] == 1].set_index("pair_id")
    benign = pairs[pairs["is_scam"] == 0].set_index("pair_id")
    result = pd.DataFrame({
        "category": scam["category"],
        "bat_duoc_lua_dao": scam["ket_luan"] == "lua_dao",
        "tha_tin_binh_thuong": benign["ket_luan"] == "binh_thuong",
    })
    result["dung_ca_cap"] = result["bat_duoc_lua_dao"] & result["tha_tin_binh_thuong"]
    return result.reset_index()
