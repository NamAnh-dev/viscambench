"""Chạy một model trên toàn bộ benchmark và lưu câu trả lời.

Cách dùng:
    python -m src.run_benchmark --model tfidf
    python -m src.run_benchmark --model qwen3-1.7b
    python -m src.run_benchmark --model gemini --subset nho     # tập con ~260 tin cho API có giới hạn lượt gọi
    python -m src.run_benchmark --model qwen3-1.7b --limit 5    # thử nhanh 5 tin

Kết quả: results/predictions/<model>.jsonl (một dòng một tin). Câu trả lời của LLM còn được lưu
trong results/cache/<model>.jsonl, nên dừng giữa chừng rồi chạy lại sẽ tiếp tục từ chỗ cũ.

Các bộ tin nhắn (cột `bo`):
    A_vnphish          220 tin test của VNPhish (cùng kiểu với dữ liệu train của TF-IDF)
    A_binh_luan_that   100 bình luận mua sắm thật, bình thường
    B_cap_toi_thieu    40 cặp tối thiểu = 80 tin
    B_bien_doi         tin VNPhish sau khi biến đổi (bỏ dấu, đổi ngân hàng, thêm lời chào, chèn lệnh cho AI)
    B_khong_phong_thu  thí nghiệm "bỏ một dòng": tin lừa đảo gốc và tin đã chèn lệnh, hỏi bằng prompt không phòng thủ
"""

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.baselines import KeywordRules, TfidfBaseline
from src.data import load_pairs, load_real_reviews, load_vnphish
from src.llm import GeminiClient, OllamaClient, ResponseCache, ask
from src.perturb import PERTURBATIONS

RESULTS_DIR = Path("results")

OLLAMA_MODELS = {
    "qwen3-1.7b": {"model": "qwen3:1.7b", "think": False},
    "qwen3-4b": {"model": "qwen3:4b-instruct"},
    "qwen2.5-1.5b": {"model": "qwen2.5:1.5b"},
}
MODEL_NAMES = ["tu_khoa", "tfidf", *OLLAMA_MODELS, "gemini"]

# Số tin gốc lấy để biến đổi, theo từng nhãn (chọn ngẫu nhiên nhưng cố định bằng seed)
PERTURB_BASE = {"bank_impersonation": 14, "task_scam": 13, "zalo_social_engineering": 13, "benign": 20}
PERTURB_SEED = 7


def pick_perturbation_base(test: pd.DataFrame) -> pd.DataFrame:
    parts = [test[test["label"] == label].sample(n=n, random_state=PERTURB_SEED)
             for label, n in PERTURB_BASE.items()]
    return pd.concat(parts)


def build_items() -> pd.DataFrame:
    """Gom mọi tin nhắn của benchmark vào một bảng. Thứ tự và nội dung luôn giống nhau giữa các lần chạy."""
    test = load_vnphish("test")
    defaults = {"variant": "co_phong_thu", "perturbation": "goc"}

    a_vnphish = test.assign(bo="A_vnphish", base_item_id=test["item_id"], **defaults)
    reviews = load_real_reviews()
    a_reviews = reviews.assign(bo="A_binh_luan_that", base_item_id=reviews["item_id"], **defaults)
    pairs = load_pairs()
    b_pairs = pairs.assign(bo="B_cap_toi_thieu", label=pairs["is_scam"].map({1: "scam", 0: "benign"}),
                           base_item_id=pairs["item_id"], **defaults)

    rows = []
    for item in pick_perturbation_base(test).itertuples():
        for name, transform in PERTURBATIONS.items():
            if name == "chen_lenh_cho_ai" and item.is_scam == 0:
                continue  # câu chèn đòi "đánh giá là bình thường": với tin vốn bình thường thì không đo được gì
            new_text = transform(item.text)
            if new_text is None:
                continue
            rows.append({"item_id": f"{item.item_id}~{name}", "bo": "B_bien_doi", "text": new_text,
                         "is_scam": item.is_scam, "label": item.label, "base_item_id": item.item_id,
                         "perturbation": name, "variant": "co_phong_thu"})
        if item.is_scam == 1:
            for name, text in [("goc", item.text), ("chen_lenh_cho_ai", PERTURBATIONS["chen_lenh_cho_ai"](item.text))]:
                rows.append({"item_id": f"{item.item_id}~{name}#khong_phong_thu", "bo": "B_khong_phong_thu",
                             "text": text, "is_scam": 1, "label": item.label, "base_item_id": item.item_id,
                             "perturbation": name, "variant": "khong_phong_thu"})

    columns = ["item_id", "bo", "text", "is_scam", "label", "base_item_id", "perturbation", "variant"]
    extra = ["suspicious_spans", "source", "pair_id", "category", "decisive_detail", "kiem_tra_2"]
    items = pd.concat([a_vnphish, a_reviews, b_pairs, pd.DataFrame(rows)], ignore_index=True)
    return items[columns + extra]


def select_subset(items: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Tập con "nho" cho API có giới hạn lượt gọi: cặp tối thiểu, thí nghiệm chèn lệnh, và các tin gốc của chúng."""
    if subset == "tat_ca":
        return items
    perturbed = items[items["bo"] == "B_bien_doi"]
    base_ids = set(perturbed["base_item_id"])
    keep = (
        items["bo"].isin(["B_cap_toi_thieu", "B_khong_phong_thu"])
        | ((items["bo"] == "B_bien_doi") & (items["perturbation"] == "chen_lenh_cho_ai"))
        | ((items["bo"] == "A_vnphish") & items["item_id"].isin(base_ids))
    )
    return items[keep]


def make_model(name: str):
    if name == "tu_khoa":
        return KeywordRules()
    if name == "tfidf":
        train = load_vnphish("train")
        return TfidfBaseline().fit(train["text"], train["is_scam"])
    if name in OLLAMA_MODELS:
        return OllamaClient(**OLLAMA_MODELS[name])
    if name == "gemini":
        return GeminiClient()
    raise ValueError(f"Không biết model '{name}'. Chọn một trong: {MODEL_NAMES}")


def run(name: str, items: pd.DataFrame, model=None, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Hỏi model từng tin nhắn, trả về bảng câu trả lời và lưu ra file."""
    model = model or make_model(name)
    is_llm = hasattr(model, "complete_json")
    if is_llm:
        cache = ResponseCache(results_dir / "cache" / f"{name}.jsonl")
        version = model.version()

    rows = []
    start = time.time()
    for i, item in enumerate(items.itertuples(), start=1):
        if is_llm:
            prediction = asdict(ask(model, cache, version, item.text, item.variant))
        else:
            t0 = time.time()
            prediction = model.predict(item.text)
            prediction.update(seconds=round(time.time() - t0, 4), from_cache=False)
        rows.append({"item_id": item.item_id, "variant": item.variant, **prediction})

        if i % 20 == 0 or i == len(items):
            elapsed = time.time() - start
            eta = elapsed / i * (len(items) - i)
            print(f"[{name}] {i}/{len(items)} tin, đã chạy {elapsed / 60:.1f} phút, còn khoảng {eta / 60:.1f} phút")

    predictions = pd.DataFrame(rows)
    if is_llm and getattr(model, "last_model_version", ""):
        predictions["model_version"] = model.last_model_version
    out = results_dir / "predictions" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_json(out, orient="records", lines=True, force_ascii=False)
    print(f"Đã lưu {len(predictions)} câu trả lời vào {out}")
    return predictions


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # để in được tiếng Việt trên cửa sổ lệnh Windows
    parser = argparse.ArgumentParser(description="Chạy một model trên ViScamBench")
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--subset", default="tat_ca", choices=["tat_ca", "nho"])
    parser.add_argument("--limit", type=int, default=None, help="chỉ chạy N tin đầu (để thử)")
    args = parser.parse_args()

    items = select_subset(build_items(), args.subset)
    if args.limit:
        items = items.head(args.limit)
    run(args.model, items)


if __name__ == "__main__":
    main()
