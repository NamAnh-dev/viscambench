# Kiểm tra rò rỉ dữ liệu VNPhish (train → test)

- Tin test trùng y hệt một tin train: **0** / 220
- Kịch bản gốc (`seed_id`) có mặt ở cả train và test: **0**

## Độ giống với tin train gần nhất (cosine TF-IDF cụm 3–5 ký tự)

| Ngưỡng | Số tin test | Tỉ lệ |
| --- | ---: | ---: |
| ≥ 0.5 | 129 | 59% |
| ≥ 0.7 | 47 | 21% |
| ≥ 0.8 | 18 | 8% |
| ≥ 0.9 | 2 | 1% |

Trung vị: 0.56. Theo nhãn:

| label                   |   mean |   50% |   max |
|:------------------------|-------:|------:|------:|
| bank_impersonation      |   0.47 |  0.46 |  0.79 |
| benign                  |   0.7  |  0.71 |  0.93 |
| task_scam               |   0.6  |  0.61 |  0.78 |
| zalo_social_engineering |   0.33 |  0.34 |  0.47 |

## Nhãn và nguồn sinh dữ liệu (tập test)

| label                   |   synthetic_claude |   synthetic_openai_compatible |
|:------------------------|-------------------:|------------------------------:|
| bank_impersonation      |                 50 |                            20 |
| benign                  |                  0 |                            66 |
| task_scam               |                  0 |                            49 |
| zalo_social_engineering |                  0 |                            35 |

Trong test, **tất cả** tin bình thường do một nguồn viết (`synthetic_openai_compatible`; ở train là 71%), và hơn 90% là thông báo ngân hàng / giao dịch. Một model có thể đạt điểm cao trên A_vnphish chỉ nhờ nhận ra văn phong "thông báo ngân hàng lịch sự" = bình thường. Vì vậy benchmark có thêm bình luận thật và cặp tối thiểu.

## 3 tin test giống train nhất

- (0.93, benign) Chào anh/chị, mã OTP của bạn để đăng nhập vào Internet Banking là 123456. Vui lòng không chia sẻ mã này với bất kỳ ai. Hạn sử dụng: 15 phút.…
- (0.93, benign) Xác nhận giao dịch: Bạn vừa chuyển 5,000,000 VND đến tài khoản 123456789. Nếu đây không phải là giao dịch của bạn, vui lòng liên hệ ngân hàng ngay lập tức.…
- (0.90, benign) Chào bạn, mã OTP của bạn là 123456. Vui lòng nhập mã này để hoàn tất quá trình đăng nhập. Mã sẽ hết hạn sau 5 phút.…
