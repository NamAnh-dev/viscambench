"""Tải dữ liệu gốc từ Hugging Face vào data/raw/ (khoảng 5 MB).

Chạy: python -m src.download_data

    VNPhish        https://huggingface.co/datasets/wikiepeidia/vnphish-dataset   (CC BY-NC 4.0)
    ViSpamReviews  https://huggingface.co/datasets/visolex/ViSpamReviews
"""

import sys
from pathlib import Path

import requests

from src.data import REVIEWS_PATH, VNPHISH_DIR

HF = "https://huggingface.co/datasets"
FILES = {
    VNPHISH_DIR / "train.jsonl": f"{HF}/wikiepeidia/vnphish-dataset/resolve/main/data/train.jsonl",
    VNPHISH_DIR / "test.jsonl": f"{HF}/wikiepeidia/vnphish-dataset/resolve/main/data/test.jsonl",
    VNPHISH_DIR / "README.md": f"{HF}/wikiepeidia/vnphish-dataset/resolve/main/README.md",
    REVIEWS_PATH: f"{HF}/visolex/ViSpamReviews/resolve/main/ViSpamReviews.csv",
}


def download(url: str, path: Path, session=requests) -> None:
    """Tải một file. Đã có thì bỏ qua (chạy lại không tải lần nữa)."""
    if path.exists():
        print(f"Đã có {path}, bỏ qua")
        return
    response = session.get(url, timeout=60)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    print(f"Đã tải {path} ({len(response.content) / 1e6:.1f} MB)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for path, url in FILES.items():
        download(url, path)


if __name__ == "__main__":
    main()
