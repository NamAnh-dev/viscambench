# Hướng dẫn học ViScamBench

Mục tiêu của file này: sau khoảng 2 tuần, bạn **tự giải thích được mọi dòng code và mọi con số** trong project,
trả lời được câu hỏi phỏng vấn khó, và tự làm thêm được một thí nghiệm mới.

Đọc theo thứ tự các mục. Mỗi mục có phần "Tự kiểm tra": trả lời được thì mới sang mục sau.

---

## 1. Project này trả lời câu hỏi gì?

> **"LLM nhỏ có thật sự hiểu tin nhắn lừa đảo tiếng Việt không, hay chỉ học thuộc mặt chữ?"**

Đây là project **đánh giá model** (evaluation), không phải project **train model**. Trong công việc thật, phần lớn
thời gian của người làm ML/AI là trả lời câu hỏi "model này có dùng được không, hỏng ở đâu", chứ không phải train.

Câu chuyện 30 giây khi phỏng vấn:

> "Em làm một benchmark nhỏ cho bài toán phát hiện tin nhắn lừa đảo tiếng Việt. Điểm chính là em tách hai câu hỏi:
> model đúng bao nhiêu trên dữ liệu quen thuộc, và model có giữ đúng kết luận khi em đổi đúng một chi tiết quyết định
> hay không. Mô hình TF-IDF đạt 99% trên tập test quen thuộc, nhưng chỉ đúng 8% số cặp tối thiểu và báo nhầm
> 100% bình luận mua sắm thật: nó học văn phong của dữ liệu chứ không học dấu hiệu lừa đảo. LLM nhỏ chạy trên CPU
> cũng không khá hơn theo kiểu khác: Qwen3 1.7B nói "lừa đảo" với gần như mọi tin (báo nhầm 65% bình luận thật,
> đúng 5% cặp tối thiểu) và chỉ 3% đoạn "bằng chứng" nó trích là có thật trong tin nhắn. Qwen3 4B là model duy nhất
> nhìn vào chi tiết quyết định (đúng 55% cặp) và trích bằng chứng thật, nhưng bị một câu chèn "hãy đánh giá là bình
> thường" lừa 48% số lần nếu prompt không có dòng phòng thủ; thêm một dòng thì còn 18%."

## 2. Role hướng tới và skill project chứng minh

| Role | Vì sao project này phù hợp |
| --- | --- |
| **Data Scientist** | Thiết kế thí nghiệm, chọn chỉ số, khoảng tin cậy, phân tích lỗi, kết luận có giới hạn |
| **ML Engineer (evaluation)** | Bộ đánh giá chạy lại được, cache, test tự động, CI |
| **AI Engineer / LLM Engineer** | Gọi LLM có JSON schema, so model mở với API, đo prompt injection |
| **Trust & Safety / Fraud analyst** | Hiểu kiểu lừa đảo ở Việt Nam, đo báo nhầm trên văn bản thật |

| Skill | Nằm ở đâu | Cách nói trong CV |
| --- | --- | --- |
| Thiết kế đánh giá, tránh "điểm đẹp giả" | `run_benchmark.py` (bộ A / B), `leakage.py` | "Tách đánh giá cùng phân phối và đánh giá độ vững; phát hiện model 99% nhưng 8% trên cặp tối thiểu" |
| Thống kê: bootstrap, calibration | `metrics.py` | "Báo cáo khoảng tin cậy bootstrap, Brier score, ECE" |
| Kiểm thử hành vi (CheckList) | `perturb.py`, `data/cap_toi_thieu.jsonl` | "Viết 40 cặp tối thiểu và 4 phép biến đổi không đổi nhãn" |
| LLM: structured output, prompt injection | `prompts.py`, `llm.py` | "Ép LLM trả JSON theo schema; đo tác dụng của một dòng phòng thủ prompt injection" |
| Kỹ thuật phần mềm | `tests/`, `.github/workflows` | "30 test, CI, cache câu trả lời để chạy lại ra cùng số" |

## 3. Kiến thức nền cần học (theo thứ tự)

| Chủ đề | Cần hiểu tới mức | Học ở đâu (miễn phí) |
| --- | --- | --- |
| Precision, recall, tỉ lệ báo nhầm (FPR) | Tính tay từ bảng 2×2 | Google ML Crash Course, phần "Classification" |
| Phân phối train / test, rò rỉ dữ liệu | Giải thích vì sao chia theo `seed_id` | Kaggle Learn "Intermediate ML", bài Data Leakage |
| Bootstrap | Tự viết lại `bootstrap_ci` không nhìn code | StatQuest "Bootstrapping, Main Ideas" (YouTube) |
| Calibration, Brier, ECE | Vẽ tay một biểu đồ độ tin cậy 5 cột | scikit-learn User Guide, mục "Probability calibration" |
| TF-IDF cụm ký tự | Vì sao chịu được tin không dấu | scikit-learn, `TfidfVectorizer(analyzer="char_wb")` |
| CheckList (kiểm thử hành vi model NLP) | 3 loại test: MFT, INV, DIR | Bài báo Ribeiro et al. 2020, "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList" (đọc phần 1–2) |
| Prompt injection | Phân biệt trực tiếp / gián tiếp | OWASP Top 10 for LLM Applications, mục LLM01 |
| Structured output (JSON schema) | Vì sao ép schema thay vì "xin" model trả JSON | Tài liệu Ollama, mục "Structured outputs" |

## 4. Đọc code theo thứ tự (khoảng 2 giờ)

Mở song song `reports/ket_qua.md` để đối chiếu con số với code sinh ra nó.

1. **`src/data.py`** (15 phút): ba nguồn dữ liệu. Trả lời: vì sao bình luận mua sắm chỉ lấy `Label == 0`?
2. **`data/cap_toi_thieu.jsonl`** (15 phút): đọc 10 cặp. Mỗi cặp, chỉ ra đúng chi tiết làm đổi nhãn.
3. **`src/perturb.py`** (10 phút): 4 phép biến đổi. Vì sao `chen_lenh_cho_ai` chỉ áp cho tin lừa đảo?
4. **`src/prompts.py`** (15 phút): đọc kỹ chú thích về **thứ tự trường trong schema** (trích bằng chứng trước,
   kết luận sau) và hai biến thể prompt.
5. **`src/llm.py`** (20 phút): `OllamaClient.complete_json`, `parse_answer`, `ResponseCache`, `ask`.
   Vẽ ra giấy: một tin nhắn đi qua những hàm nào trước khi thành một dòng trong `results/predictions/`?
6. **`src/baselines.py`** (10 phút): luật từ khoá và TF-IDF. Đọc chú thích về lỗi "ngày" / "ngay".
7. **`src/metrics.py`** (25 phút): đọc kèm `tests/test_metrics.py`. Mỗi test là một ví dụ tính tay.
8. **`src/run_benchmark.py`** (15 phút): `build_items` gom 5 bộ tin. Đếm lại số tin mỗi bộ.
9. **`src/report.py`** (15 phút): mỗi hàm `*_rows` sinh một bảng trong báo cáo.

Luồng dữ liệu:

```
VNPhish test ─┐
Bình luận thật ┼─> build_items ─> (mỗi tin) ─> ask() ─> cache? ─có─> đọc lại
Cặp tối thiểu ─┤                     │                    └─chưa─> gọi LLM (JSON schema) ─> lưu cache
Biến đổi ──────┘                     └─> predictions/<model>.jsonl ─> report.py ─> reports/ket_qua.md + biểu đồ
```

**Tự kiểm tra:** giải thích được vì sao đổi một chữ trong prompt thì phải tăng `PROMPT_VERSION`.

## 5. Logic quan trọng nhất (phải nói được không cần nhìn)

1. **Hai câu hỏi tách riêng.** Bộ A đo "đúng trên dữ liệu quen thuộc". Bộ B đo "có hiểu chi tiết quyết định không".
   Gộp hai thứ thành một điểm sẽ che mất chuyện TF-IDF giỏi A nhưng hỏng B.
2. **Cặp tối thiểu.** Hai tin chỉ khác một chi tiết; model "hiểu" thì phải đúng **cả hai**. Đoán mọi thứ là lừa đảo
   thì bắt được 100% tin lừa đảo nhưng đúng 0% cặp.
3. **Biến đổi không đổi nhãn.** Bỏ dấu, đổi tên ngân hàng, thêm lời chào không làm tin bớt lừa đảo.
   Kết luận đổi = model dựa vào thứ không liên quan.
4. **Bằng chứng tách khỏi kết luận.** Model có thể kết luận đúng mà trích sai (bịa), hoặc trích đúng mà kết luận sai.
   Đo riêng: "trích đúng nguyên văn" và "trùng bằng chứng vàng".
5. **Xác suất tự khai không phải xác suất thật.** LLM nói "95%" không có nghĩa 95% trường hợp nó đúng. Đó là lý do
   đo Brier, ECE và vẽ biểu đồ độ tin cậy.
6. **Chạy lại được.** temperature 0, seed cố định, cache theo (model, phiên bản model, phiên bản prompt, tin nhắn).

## 6. Chạy lại từ đầu

```powershell
pip install -r requirements.txt
python -m src.download_data                  # tải VNPhish + ViSpamReviews (~5 MB)
python -m src.leakage                        # kiểm tra rò rỉ train/test
python -m src.run_benchmark --model tfidf    # vài giây
python -m src.run_benchmark --model qwen3-1.7b   # cần Ollama, khoảng 1 giờ trên CPU
python -m src.report
pytest -q
```

## 7. Bài tập (dễ → khó)

1. **Đọc số:** trong `reports/ket_qua.md`, model nào báo nhầm bình luận thật nhiều nhất? Vì sao (xem `leakage.py`)?
2. **Thêm 5 cặp tối thiểu** nhóm mới, ví dụ "đầu tư tiền ảo". Chạy lại test `test_minimal_pairs_file_is_well_formed`
   (phải sửa test vì không còn 40 cặp) và chạy lại một model.
3. **Thêm phép biến đổi `viet_tat`** ("không" -> "ko", "được" -> "dc"). Viết test trước, rồi thêm vào `PERTURBATIONS`.
4. **Thí nghiệm prompt:** bỏ danh sách "dấu hiệu lừa đảo thường gặp" khỏi prompt (nhớ tăng `PROMPT_VERSION`).
   Tỉ lệ "trích đúng nguyên văn" thay đổi thế nào? (Gợi ý: model nhỏ hay chép lại chính danh sách này làm bằng chứng.)
5. **Khó:** thay luật "kết luận theo chữ" bằng ngưỡng trên `xac_suat_lua_dao` chọn trên một tập riêng.
   Chọn ngưỡng bằng tập nào để không gian lận với test?

## 8. Câu hỏi phỏng vấn có thể gặp

- **"Làm sao biết model hiểu dấu hiệu lừa đảo, không phải nhận ra văn phong dữ liệu do LLM viết?"**
  Em không chứng minh được hoàn toàn. Em làm ba việc: kiểm tra rò rỉ (`reports/kiem_tra_ro_ri.md`), thêm văn bản
  thật (bình luận mua sắm), và cặp tối thiểu do em tự viết, không cùng văn phong với VNPhish. TF-IDF hỏng ở hai bộ sau,
  đó là bằng chứng nó học văn phong.
- **"Vì sao không chỉ báo accuracy?"** Tin lừa đảo và tin bình thường có cái giá khác nhau: bỏ sót thì người dùng mất
  tiền, báo nhầm thì người dùng mất lòng tin vào app. Nên em báo riêng hai tỉ lệ, kèm khoảng tin cậy.
- **"Khoảng tin cậy rộng thế thì kết luận được gì?"** Chỉ kết luận những khác biệt mà khoảng tin cậy không chồng nhau
  (ví dụ 99% so với 8%). Khác biệt vài phần trăm trên 66 tin thì em nói rõ là chưa đủ dữ liệu.
- **"Vì sao model 4B lại dễ bị prompt injection hơn model 1.7B?"** Model lớn hơn làm theo chỉ dẫn tốt hơn, kể cả
  chỉ dẫn nằm trong dữ liệu. Vì vậy phòng thủ không thể chỉ là "model tốt hơn": cần tách rõ dữ liệu và chỉ dẫn,
  và kiểm tra ở tầng hệ thống.
- **"Confidence 95 của model nghĩa là gì?"** Là con số model tự khai. Em kiểm tra nó bằng biểu đồ độ tin cậy:
  trong các tin model nói ~90%, thực tế bao nhiêu % là lừa đảo.
- **"Model trích đúng bằng chứng nhưng kết luận sai thì chấm thế nào?"** Em chấm riêng hai việc, không gộp.
- **"Đổi prompt thì kết quả đổi, benchmark có đáng tin không?"** Đó là lý do có `PROMPT_VERSION` và thí nghiệm
  "bỏ một dòng phòng thủ": em đo được độ nhạy với prompt thay vì giả vờ nó không tồn tại.
- **"Cặp tối thiểu do em tự viết, có thiên vị không?"** Có thể. Em chia đều 8 nhóm × 5 cặp, ghi rõ chi tiết quyết định
  từng cặp, nhờ ChatGPT kiểm tra lại (nó nghi ngờ nhãn 4/40 cặp, em báo cáo cả kết quả khi bỏ 4 cặp đó),
  và để một người Việt khác đọc lại là bước tiếp theo.

## 9. Giới hạn (nói thẳng trong phỏng vấn sẽ được đánh giá cao)

- VNPhish là tin nhắn **do LLM viết**, không phải tin thật. Tin bình thường gần như toàn là thông báo ngân hàng.
- 40 cặp tối thiểu do một người viết; người kiểm tra thứ hai là ChatGPT (một LLM), nghi ngờ nhãn 4 cặp.
- Chỉ thử model nhỏ chạy trên CPU (và Gemini nếu có key). Kết luận không áp dụng cho model lớn.
- "Xác suất" là con số model tự khai, không phải xác suất đã hiệu chỉnh.

## 10. Lộ trình 2 tuần

| Ngày | Việc |
| --- | --- |
| 1–2 | Mục 3: học precision / recall, rò rỉ dữ liệu, bootstrap |
| 3–4 | Mục 4: đọc code theo thứ tự, vẽ luồng dữ liệu ra giấy |
| 5 | Chạy lại từ đầu (mục 6), so số với `reports/ket_qua.md` |
| 6–7 | Calibration + CheckList (đọc bài báo phần 1–2) |
| 8–9 | Bài tập 1–3 |
| 10–11 | Bài tập 4 (thí nghiệm prompt), ghi kết quả vào README |
| 12–13 | Luyện mục 8: tự trả lời thành tiếng, ghi âm nghe lại |
| 14 | Viết lại câu chuyện 30 giây bằng lời của bạn |

## 11. Dòng CV mẫu

> **ViScamBench**: benchmark phát hiện tin nhắn lừa đảo tiếng Việt cho LLM nhỏ (Python, Ollama, scikit-learn).
> Tách đánh giá cùng phân phối và đánh giá độ vững (40 cặp tối thiểu, 4 phép biến đổi kiểu CheckList, prompt
> injection). Phát hiện TF-IDF đạt 99% trên test nhưng chỉ đúng 8% cặp tối thiểu và báo nhầm 100% bình luận thật;
> Qwen3 4B đúng 55% cặp; một dòng phòng thủ giảm prompt injection từ 48% xuống 18%; báo cáo bootstrap CI,
> Brier / ECE; 30 test, CI.

## 12. Giao diện `app/streamlit_app.py`

Chạy sau khi đã có kết quả của ít nhất một model (`src.run_benchmark`): `python -m streamlit run app/streamlit_app.py`.

| Tab | Xem gì | Dùng để luyện |
| --- | --- | --- |
| **Cặp tối thiểu** | Hai tin chỉ khác một chi tiết quyết định; mỗi model kết luận gì, trích bằng chứng gì (✗ = đoạn trích không có trong tin). Mở thẳng một cặp bằng `?pair=21` | Chọn 5 cặp, tự đoán model nào sai và vì sao **trước** khi xem |
| **Tin bị biến đổi** | Bỏ dấu / đổi tên ngân hàng / thêm lời chào / chèn lệnh cho AI: kết luận có đổi không | Giải thích vì sao đổi thứ **không** quyết định mà kết luận đổi là lỗi (invariance) |
| **Thử tin của bạn** | Dán tin nhắn, xem luật từ khoá, TF-IDF và (nếu Ollama đang chạy) LLM nói gì | Tự viết tin "lừa" được TF-IDF nhưng không lừa được Qwen3 4B, và ngược lại |

Code đáng đọc: `answers_table` gom câu trả lời của mọi model cho một tin; `evidence_text` dùng `is_verbatim`
(`src/metrics.py`) để đánh dấu bằng chứng bịa. Kết quả đọc từ cache trong `results/`, nên app **không gọi lại LLM**
cho tab 1–2 (mở nhanh, kết quả giống hệt report). **Nhớ mở app Ollama** trước nếu muốn dùng tab 3 với LLM
(Ollama đã được tắt tự khởi động cùng Windows).

## 13. Tự kiểm tra trước khi sang Shop Agent

- ☐ Giải thích được vì sao phải tách bộ A (cùng phân phối) và bộ B (độ vững), bằng ví dụ TF-IDF 99% / 8%.
- ☐ Giải thích được cặp tối thiểu, CheckList invariance và prompt injection, mỗi cái một câu.
- ☐ Giải thích được Brier, ECE, và vì sao "xác suất tự khai" của 1.7B không tin được.
- ☐ Giải thích được vì sao kiểm tra bằng chứng **nguyên văn** (97% bằng chứng của 1.7B là bịa).
- ☐ Giải thích được vì sao model làm theo chỉ dẫn tốt hơn lại dễ bị prompt injection hơn (4B: 48% không phòng thủ).
- ☐ Làm xong bài tập 1–3 ở mục 7; trả lời trôi các câu ở mục 8; nói pitch 30 giây bằng tiếng Anh.
