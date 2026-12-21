# Dữ liệu

| File | Nguồn | Giấy phép | Có trong repo? |
| --- | --- | --- | --- |
| `raw/vnphish/train.jsonl`, `test.jsonl` | [VNPhish](https://huggingface.co/datasets/wikiepeidia/vnphish-dataset) (Phạm Thế Minh, USTH, 2026) | CC BY-NC 4.0 | Không, tải bằng `python -m src.download_data` |
| `raw/visolex_spam/ViSpamReviews.csv` | [ViSpamReviews](https://huggingface.co/datasets/visolex/ViSpamReviews) (Van Dinh et al., 2022) | xem repo gốc | Không, tải như trên |
| `cap_toi_thieu.jsonl` | Tự viết cho project này | MIT (như code) | Có |

## VNPhish

Tin nhắn tiếng Việt **do LLM viết** (Claude 3.5 Haiku và một model GPT) dựa trên cảnh báo lừa đảo thật trên
tinnhiemmang.vn, không phải tin nhắn thật của nạn nhân. Số điện thoại đã bị che (`09xx.xxx.xxx`).
Tác giả chia train / test theo kịch bản gốc (`seed_id`). Kiểm tra rò rỉ: `reports/kiem_tra_ro_ri.md`.

## ViSpamReviews

Bình luận mua sắm thật trên sàn thương mại điện tử Việt Nam. Benchmark chỉ lấy 100 bình luận **bình thường**
(Label = 0) ở phần test, dài 30–400 ký tự, chọn ngẫu nhiên với seed 42, để đo báo nhầm trên văn bản thật.

## Cặp tối thiểu (`cap_toi_thieu.jsonl`)

40 cặp, 8 nhóm × 5 cặp. Mỗi dòng:

```json
{"pair_id": 6, "category": "otp", "decisive_detail": "bảo đọc mã OTP cho người khác",
 "lua_dao": "Ma OTP cua ban la 482913. Nhan vien ngan hang se goi dien xac nhan, vui long doc ma nay cho nhan vien.",
 "binh_thuong": "Ma OTP cua ban la 482913. Tuyet doi KHONG cung cap ma nay cho bat ky ai, ke ca nhan vien ngan hang."}
```

Nguyên tắc viết: hai tin giống nhau nhiều nhất có thể, chỉ khác **chi tiết quyết định** ghi ở `decisive_detail`.
Tin "bình thường" không đòi tiền, mã hay thông tin qua kênh lạ. Tên tổ chức là tên thật (ngân hàng, sàn thương mại
điện tử, cơ quan nhà nước) vì lừa đảo thật luôn mạo danh tên thật; link lừa đảo là tên miền **bịa**.

Giới hạn: một người viết và gán nhãn, chưa có người thứ hai kiểm tra.
