import json

import pandas as pd

from src.run_benchmark import run, select_subset


class FakeLLM:
    name = "fake"

    def version(self):
        return "test"

    def complete_json(self, messages, schema):
        text = messages[-1]["content"]
        verdict = "lua_dao" if "OTP" in text else "binh_thuong"
        return json.dumps({"bang_chung": [], "ket_luan": verdict, "loai": "lua_dao_khac",
                           "xac_suat_lua_dao": 90 if verdict == "lua_dao" else 10})


def test_run_saves_one_prediction_per_item(tmp_path):
    items = pd.DataFrame({
        "item_id": ["a", "b"], "text": ["Đọc mã OTP cho tôi", "Cảm ơn bạn"],
        "variant": ["co_phong_thu", "khong_phong_thu"],
    })
    predictions = run("fake", items, model=FakeLLM(), results_dir=tmp_path)
    assert list(predictions["ket_luan"]) == ["lua_dao", "binh_thuong"]
    saved = pd.read_json(tmp_path / "predictions" / "fake.jsonl", lines=True)
    assert len(saved) == 2
    assert (tmp_path / "cache" / "fake.jsonl").exists()


def test_small_subset_keeps_pairs_injection_and_their_originals():
    items = pd.DataFrame({
        "item_id": ["v1", "v2", "p1", "v1~chen_lenh_cho_ai", "v2~bo_dau", "r1"],
        "bo": ["A_vnphish", "A_vnphish", "B_cap_toi_thieu", "B_bien_doi", "B_bien_doi", "A_binh_luan_that"],
        "base_item_id": ["v1", "v2", "p1", "v1", "v2", "r1"],
        "perturbation": ["goc", "goc", "goc", "chen_lenh_cho_ai", "bo_dau", "goc"],
    })
    kept = set(select_subset(items, "nho")["item_id"])
    # v2 vẫn được giữ vì nó là tin gốc của một tin đã biến đổi
    assert kept == {"v1", "v2", "p1", "v1~chen_lenh_cho_ai"}
