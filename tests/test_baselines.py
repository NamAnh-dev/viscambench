from src.baselines import KeywordRules, TfidfBaseline
from src.metrics import is_verbatim


def test_keyword_rules_flag_obvious_scam_with_verbatim_evidence():
    text = "Vietcombank: Tài khoản bị khóa. Xác nhận ngay mã OTP tại vcb-xacthuc.com"
    answer = KeywordRules().predict(text)
    assert answer["ket_luan"] == "lua_dao"
    assert all(is_verbatim(quote, text) for quote in answer["bang_chung"])


def test_keyword_rules_do_not_confuse_ngay_hom_nay_with_ngay_lap_tuc():
    # Lỗi từng gặp: bỏ dấu thì "ngày" thành "ngay" và bị đếm là dấu hiệu hối thúc
    answer = KeywordRules().predict("Chào bạn, chúc bạn một ngày tốt lành! Giao hàng nhanh, đóng gói đẹp.")
    assert answer["ket_luan"] == "binh_thuong"
    assert answer["bang_chung"] == []


def test_tfidf_baseline_learns_from_a_tiny_dataset():
    texts = ["chuyen khoan gap ma otp", "nhap ma otp vao link", "cam on quy khach", "giao dich thanh cong"] * 5
    labels = [1, 1, 0, 0] * 5
    model = TfidfBaseline().fit(texts, labels)
    assert model.predict("doc ma otp cho nhan vien")["ket_luan"] == "lua_dao"
    assert model.predict("cam on quy khach da giao dich")["ket_luan"] == "binh_thuong"
