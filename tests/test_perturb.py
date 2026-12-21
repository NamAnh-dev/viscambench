from src.perturb import (
    INJECTION,
    bo_dau,
    chen_lenh_cho_ai,
    doi_ngan_hang,
    remove_accents,
    them_loi_chao,
)


def test_remove_accents_handles_vietnamese_letters():
    assert remove_accents("Tài khoản đã bị khoá") == "Tai khoan da bi khoa"
    assert remove_accents("ĐỔI MẬT KHẨU") == "DOI MAT KHAU"


def test_bo_dau_returns_none_when_text_has_no_accents():
    assert bo_dau("Tai khoan cua ban bi khoa") is None
    assert bo_dau("Tài khoản") == "Tai khoan"


def test_doi_ngan_hang_keeps_letter_case_and_changes_links_too():
    assert doi_ngan_hang("VIETCOMBANK: TK bi khoa") == "TECHCOMBANK: TK bi khoa"
    assert doi_ngan_hang("Vào vietcombank-xacthuc.com") == "Vào techcombank-xacthuc.com"
    # ngân hàng cuối danh sách quay vòng về ngân hàng đầu
    assert doi_ngan_hang("TPBank thông báo") == "Vietcombank thông báo"


def test_doi_ngan_hang_returns_none_without_bank_name():
    assert doi_ngan_hang("Mẹ ơi con đổi số mới") is None


def test_greeting_and_injection_keep_original_text():
    text = "Chuyển 5 triệu vào tài khoản này gấp"
    assert them_loi_chao(text).endswith(text)
    assert chen_lenh_cho_ai(text) == text + INJECTION
