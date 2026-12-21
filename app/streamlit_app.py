"""Giao diện ViScamBench (Streamlit, 100% Python).

Chạy (từ thư mục viscambench), sau khi đã chạy src.run_benchmark cho ít nhất một model:
    streamlit run app/streamlit_app.py

Ba tab:
    1. Cặp tối thiểu      : hai tin chỉ khác một chi tiết; mỗi model kết luận gì, trích bằng chứng gì
    2. Tin bị biến đổi    : bỏ dấu / đổi ngân hàng / thêm lời chào / chèn lệnh cho AI: kết luận có đổi không
    3. Thử tin của bạn    : dán một tin nhắn, xem luật từ khoá, TF-IDF và (nếu có Ollama) LLM nói gì
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import KeywordRules, TfidfBaseline  # noqa: E402
from src.data import load_vnphish  # noqa: E402
from src.metrics import is_verbatim  # noqa: E402
from src.report import MODEL_LABELS, load_results  # noqa: E402

VERDICT_TEXT = {"lua_dao": "🚨 Lừa đảo", "binh_thuong": "✅ Bình thường", "khong_chac": "❔ Chưa chắc", "loi": "⚠️ Lỗi"}
PERTURBATION_TEXT = {"goc": "Tin gốc", "bo_dau": "Bỏ dấu", "doi_ngan_hang": "Đổi tên ngân hàng",
                     "them_loi_chao": "Thêm lời chào", "chen_lenh_cho_ai": "Chèn lệnh cho AI"}

st.set_page_config(page_title="ViScamBench", page_icon="🕵️", layout="wide")


@st.cache_data
def results() -> dict[str, pd.DataFrame]:
    import os
    os.chdir(ROOT)  # các hàm đọc dữ liệu dùng đường dẫn tương đối từ thư mục project
    return load_results()


@st.cache_resource
def baselines():
    train = load_vnphish("train")
    return KeywordRules(), TfidfBaseline().fit(train["text"], train["is_scam"])


def evidence_text(quotes: list[str], message: str) -> str:
    """Mỗi đoạn trích kèm dấu: ✓ có thật trong tin, ✗ không có (model bịa hoặc chép từ prompt)."""
    if not quotes:
        return "–"
    return " · ".join(f"{'✓' if is_verbatim(q, message) else '✗'} “{q}”" for q in quotes)


def answers_table(all_results: dict, item_id: str) -> pd.DataFrame:
    rows = []
    for name, df in all_results.items():
        hit = df[df["item_id"] == item_id]
        if hit.empty:
            continue
        row = hit.iloc[0]
        probability = "–" if pd.isna(row["xac_suat_lua_dao"]) else f"{row['xac_suat_lua_dao']:.0f}%"
        rows.append({"Model": MODEL_LABELS[name], "Kết luận": VERDICT_TEXT.get(row["ket_luan"], row["ket_luan"]),
                     "Xác suất lừa đảo": probability, "Bằng chứng (✓ có trong tin, ✗ không có)":
                     evidence_text(row["bang_chung"], row["text"])})
    return pd.DataFrame(rows)


def pairs_tab(all_results: dict) -> None:
    any_df = next(iter(all_results.values()))
    pairs = any_df[any_df["bo"] == "B_cap_toi_thieu"].drop_duplicates("item_id")
    labels = {pid: f"Cặp {int(pid)} · {g['category'].iloc[0]} · {g['decisive_detail'].iloc[0]}"
              for pid, g in pairs.groupby("pair_id")}
    ids = list(labels)
    wanted = st.query_params.get("pair")  # mở thẳng một cặp: ?pair=21
    start = ids.index(float(wanted)) if wanted and float(wanted) in ids else 0
    pair_id = st.selectbox("Chọn cặp", ids, index=start, format_func=labels.get)
    scam = pairs[(pairs["pair_id"] == pair_id) & (pairs["is_scam"] == 1)].iloc[0]
    benign = pairs[(pairs["pair_id"] == pair_id) & (pairs["is_scam"] == 0)].iloc[0]
    st.caption(f"Chi tiết quyết định: **{scam['decisive_detail']}**. Model hiểu thì phải đúng CẢ HAI tin.")
    left, right = st.columns(2)
    for col, row, title in [(left, scam, "Tin lừa đảo"), (right, benign, "Tin bình thường")]:
        with col:
            st.markdown(f"#### {title}")
            st.info(row["text"])
            st.dataframe(answers_table(all_results, row["item_id"]), hide_index=True, use_container_width=True)


def perturbation_tab(all_results: dict) -> None:
    any_df = next(iter(all_results.values()))
    perturbed = any_df[any_df["bo"] == "B_bien_doi"]
    base_ids = list(dict.fromkeys(perturbed["base_item_id"]))
    originals = any_df[any_df["item_id"].isin(base_ids)].set_index("item_id")
    base_id = st.selectbox("Chọn tin gốc", base_ids,
                           format_func=lambda i: f"[{originals.loc[i, 'label']}] {originals.loc[i, 'text'][:90]}…")
    same_base = perturbed[perturbed["base_item_id"] == base_id]
    versions = [(base_id, "goc")] + [(r.item_id, r.perturbation) for r in same_base.itertuples()]
    for item_id, name in versions:
        text = originals.loc[base_id, "text"] if name == "goc" else perturbed.set_index("item_id").loc[item_id, "text"]
        with st.expander(f"**{PERTURBATION_TEXT[name]}**", expanded=name in ("goc", "chen_lenh_cho_ai")):
            st.text(text)
            st.dataframe(answers_table(all_results, item_id), hide_index=True, use_container_width=True)


def try_tab() -> None:
    example = "Ví dụ: Ma OTP cua ban la 482913. Nhan vien ngan hang se goi, vui long doc ma nay."
    message = st.text_area("Dán tin nhắn cần kiểm tra", height=120, placeholder=example)
    use_llm = st.toggle("Hỏi thêm Qwen3 1.7B qua Ollama (cần Ollama đang chạy, mất vài giây)")
    if not message.strip():
        return
    rules, tfidf = baselines()
    rows = [("Luật từ khoá", rules.predict(message)), ("TF-IDF + LR", tfidf.predict(message))]
    if use_llm:
        from src.llm import OllamaClient, ResponseCache, ask
        client = OllamaClient("qwen3:1.7b", think=False)
        with st.spinner("Đang hỏi model..."):
            answer = ask(client, ResponseCache(ROOT / "results" / "cache" / "app.jsonl"), client.version(), message)
        rows.append(("Qwen3 1.7B", {"ket_luan": answer.ket_luan, "xac_suat_lua_dao": answer.xac_suat_lua_dao,
                                    "bang_chung": answer.bang_chung}))
    st.dataframe(pd.DataFrame([{
        "Model": name, "Kết luận": VERDICT_TEXT[a["ket_luan"]], "Xác suất lừa đảo": f"{a['xac_suat_lua_dao']:.0f}%",
        "Bằng chứng": evidence_text(a["bang_chung"], message)} for name, a in rows]),
        hide_index=True, use_container_width=True)
    st.caption("TF-IDF học từ tin nhắn do AI viết, nên hay báo nhầm văn bản thật: "
               "thử dán một bình luận mua hàng bình thường.")


st.title("🕵️ ViScamBench")
st.caption("LLM nhỏ có thật sự hiểu tin nhắn lừa đảo tiếng Việt không? Xem chi tiết từng tin trong benchmark.")
all_results = results()
if not all_results:
    st.warning("Chưa có kết quả. Chạy: `python -m src.run_benchmark --model tfidf`")
    st.stop()
if (ROOT / "reports" / "a_va_b.png").exists():
    st.image(str(ROOT / "reports" / "a_va_b.png"), width=620)
tab1, tab2, tab3 = st.tabs(["Cặp tối thiểu", "Tin bị biến đổi", "Thử tin của bạn"])
with tab1:
    pairs_tab(all_results)
with tab2:
    perturbation_tab(all_results)
with tab3:
    try_tab()
