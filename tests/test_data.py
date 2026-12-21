import json

import pandas as pd

from src.data import PAIRS_PATH, load_pairs, load_real_reviews, load_vnphish


def test_minimal_pairs_file_is_well_formed():
    pairs = [json.loads(line) for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pairs) == 40
    assert len({p["pair_id"] for p in pairs}) == 40
    assert all(p["lua_dao"] != p["binh_thuong"] for p in pairs)
    # 8 nhóm, mỗi nhóm 5 cặp: không nhóm nào lấn át kết quả chung
    counts = pd.Series([p["category"] for p in pairs]).value_counts()
    assert len(counts) == 8 and set(counts) == {5}
    # Ý kiến người kiểm tra thứ hai chỉ nhận các giá trị đã định nghĩa
    assert {p["kiem_tra_2"] for p in pairs} <= {"dong_y", "da_sua", "khac_nhieu_chi_tiet", "nhan_mo_ho"}


def test_load_pairs_gives_two_rows_per_pair():
    df = load_pairs()
    assert len(df) == 80
    assert df.groupby("pair_id")["is_scam"].sum().eq(1).all()


def test_load_vnphish_adds_ids_and_binary_label(tmp_path):
    rows = [{"text": "a", "label": "benign"}, {"text": "b", "label": "task_scam"}]
    (tmp_path / "test.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    df = load_vnphish("test", folder=tmp_path)
    assert list(df["item_id"]) == ["vnphish-test-0", "vnphish-test-1"]
    assert list(df["is_scam"]) == [0, 1]


def test_load_real_reviews_keeps_only_normal_long_reviews_from_test(tmp_path):
    long_text = "Giao hàng nhanh, sản phẩm đúng mô tả, đóng gói cẩn thận."
    df = pd.DataFrame({
        "dataset": "ViSpamReviews", "type": ["test", "test", "test", "train"], "index": [0, 1, 2, 3],
        "Comment": [long_text, "ok", long_text + " spam", long_text], "Label": [0, 0, 1, 0], "SpamLabel": 0,
    })
    path = tmp_path / "reviews.csv"
    df.to_csv(path, index=False)
    reviews = load_real_reviews(n=1, path=path)
    assert list(reviews["item_id"]) == ["review-0"]
    assert reviews["is_scam"].eq(0).all()
