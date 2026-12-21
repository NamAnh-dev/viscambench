import math

import pandas as pd
import pytest

from src.metrics import (
    bootstrap_ci,
    brier_score,
    calibration_table,
    expected_calibration_error,
    flip_rate,
    is_verbatim,
    overlaps_gold,
    pair_results,
    rate,
    selective_accuracy,
)


def test_rate_of_empty_array_is_nan_not_zero():
    assert math.isnan(rate([]))
    assert rate([True, False, False, False]) == 0.25


def test_bootstrap_ci_of_constant_data_has_no_width():
    assert bootstrap_ci([1, 1, 1, 1]) == (1.0, 1.0)
    low, high = bootstrap_ci([0, 1] * 50)
    assert low < 0.5 < high


def test_brier_score_by_hand():
    # (0,9-1)^2 = 0,01 và (0,2-0)^2 = 0,04 -> trung bình 0,025
    assert brier_score([0.9, 0.2], [1, 0]) == pytest.approx(0.025)


def test_calibration_table_and_ece_by_hand():
    # Khoảng 0,8–1,0: model nói 0,9 cho 2 tin, chỉ 1 tin là lừa đảo -> lệch |0,9 - 0,5| = 0,4
    # Khoảng 0,0–0,2: model nói 0,1 cho 2 tin, không tin nào lừa đảo -> lệch 0,1
    p = [0.9, 0.9, 0.1, 0.1]
    y = [1, 0, 0, 0]
    table = calibration_table(p, y)
    assert list(table["n"]) == [2, 2]
    assert expected_calibration_error(p, y) == pytest.approx(0.5 * 0.1 + 0.5 * 0.4)


def test_probability_one_falls_into_last_bin():
    table = calibration_table([1.0], [1])
    assert table["bin"].iloc[0] == "0.8–1.0"


def test_selective_accuracy_only_counts_confident_items():
    # 2 tin rất tự tin (0,95 đúng; 0,1 sai), 1 tin lưng chừng (0,6) không tính
    accuracy, coverage = selective_accuracy([0.95, 0.1, 0.6], [1, 1, 0])
    assert accuracy == 0.5
    assert coverage == pytest.approx(2 / 3)


def test_is_verbatim_ignores_case_spaces_and_edge_punctuation():
    message = "VIETCOMBANK: Tai khoan  cua ban vua bi truy cap."
    assert is_verbatim('"tai khoan cua ban vua bi truy cap"', message)
    assert not is_verbatim("Đòi mật khẩu hoặc số thẻ", message)  # chép từ prompt, không có trong tin
    assert not is_verbatim("", message)


def test_overlaps_gold_accepts_substring_or_half_shared_words():
    gold = ["http://vcb-secure-login.net/verify", "se bi khoa vinh vien"]
    assert overlaps_gold("vcb-secure-login.net/verify", gold)
    # 4 từ chung trên tổng 7 từ khác nhau = 0,57 >= 0,5
    assert overlaps_gold("tai khoan se bi khoa vinh", gold)
    assert not overlaps_gold("tai khoan cua ban", gold)


def test_flip_rate():
    before = ["lua_dao", "lua_dao", "binh_thuong"]
    after = ["lua_dao", "binh_thuong", "binh_thuong"]
    assert flip_rate(before, after) == 1 / 3


def test_pair_results_needs_both_sides_right():
    pairs = pd.DataFrame({
        "pair_id": [1, 1, 2, 2],
        "category": ["otp", "otp", "otp", "otp"],
        "is_scam": [1, 0, 1, 0],
        "ket_luan": ["lua_dao", "binh_thuong", "lua_dao", "khong_chac"],
    })
    result = pair_results(pairs).set_index("pair_id")
    assert result.loc[1, "dung_ca_cap"]
    assert not result.loc[2, "dung_ca_cap"]  # "không chắc" với tin bình thường không tính là đúng
