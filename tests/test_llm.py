import json

from src.llm import ResponseCache, ask, cache_key, parse_answer


class FakeClient:
    """Thay cho LLM thật trong test: trả một câu trả lời cố định và đếm số lần bị gọi."""

    name = "fake-model"

    def __init__(self, answer: dict):
        self.answer = answer
        self.calls = 0

    def complete_json(self, messages, schema):
        self.calls += 1
        return json.dumps(self.answer, ensure_ascii=False)


GOOD = {"bang_chung": ["xac nhan ngay"], "ket_luan": "lua_dao", "loai": "gia_danh_ngan_hang",
        "xac_suat_lua_dao": 95}


def test_parse_answer_reads_valid_json():
    answer = parse_answer(json.dumps(GOOD))
    assert answer["ket_luan"] == "lua_dao"
    assert answer["xac_suat_lua_dao"] == 95.0
    assert answer["bang_chung"] == ["xac nhan ngay"]


def test_parse_answer_marks_broken_json_as_error():
    assert parse_answer("{không phải json")["ket_luan"] == "loi"
    assert parse_answer(json.dumps({"ket_luan": "co_le"}))["ket_luan"] == "loi"


def test_parse_answer_clamps_probability_and_drops_empty_quotes():
    raw = json.dumps({**GOOD, "xac_suat_lua_dao": 150, "bang_chung": ["", "  ", "a", "b", "c"]})
    answer = parse_answer(raw)
    assert answer["xac_suat_lua_dao"] == 100.0
    assert answer["bang_chung"] == ["a", "b"]


def test_cache_key_changes_with_prompt_variant_and_model_version():
    base = cache_key("m", "v1", "co_phong_thu", "tin")
    assert base != cache_key("m", "v1", "khong_phong_thu", "tin")
    assert base != cache_key("m", "v2", "co_phong_thu", "tin")
    assert base == cache_key("m", "v1", "co_phong_thu", "tin")


def test_ask_calls_model_once_then_reads_cache(tmp_path):
    client = FakeClient(GOOD)
    cache = ResponseCache(tmp_path / "cache.jsonl")
    first = ask(client, cache, "v1", "Tin nhắn thử")
    second = ask(client, cache, "v1", "Tin nhắn thử")
    assert client.calls == 1
    assert not first.from_cache and second.from_cache
    assert second.ket_luan == "lua_dao"

    # Mở lại cache từ file (như khi chạy lại chương trình): vẫn không cần gọi model
    reopened = ResponseCache(tmp_path / "cache.jsonl")
    ask(client, reopened, "v1", "Tin nhắn thử")
    assert client.calls == 1
