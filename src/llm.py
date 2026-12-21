"""Gọi LLM, đọc câu trả lời JSON, và lưu cache.

Hai loại client có cùng một hàm `complete_json(messages, schema) -> str`:
    OllamaClient  model mở chạy trên máy (http://localhost:11434), miễn phí
    GeminiClient  model của Google qua API (cần biến môi trường GEMINI_API_KEY)

Vì sao cần cache?
    Chạy một model nhỏ trên CPU mất vài giây mỗi tin; cả benchmark mất hàng giờ.
    Mỗi câu trả lời được lưu lại với khoá = (model, phiên bản model, phiên bản prompt, biến thể prompt, tin nhắn).
    Chạy lại thì đọc từ cache: nhanh, miễn phí, và ra đúng con số cũ.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from src.prompts import ANSWER_SCHEMA, PROMPT_VERSION, build_messages

VERDICTS = {"lua_dao", "binh_thuong", "khong_chac"}


class OllamaClient:
    """Model chạy bằng Ollama. temperature = 0 và seed cố định để kết quả lặp lại được."""

    def __init__(self, model: str, think: bool | None = None, host: str = "http://localhost:11434",
                 timeout: int = 600):
        self.model = model
        self.think = think  # Qwen3 có chế độ "suy nghĩ" dài; tắt đi cho nhanh (think=False)
        self.host = host
        self.timeout = timeout

    @property
    def name(self) -> str:
        return self.model

    def version(self) -> str:
        """12 ký tự đầu của mã băm file model: tải lại bản khác thì mã đổi, cache cũ không bị dùng nhầm."""
        tags = requests.get(f"{self.host}/api/tags", timeout=10).json()["models"]
        for tag in tags:
            if tag["name"] == self.model:
                return tag["digest"][:12]
        raise ValueError(f"Ollama chưa có model {self.model}. Chạy: ollama pull {self.model}")

    def complete_json(self, messages: list[dict], schema: dict) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "format": schema,  # Ollama ép model chỉ được sinh JSON đúng schema
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096},
        }
        if self.think is not None:
            body["think"] = self.think
        response = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        response.raise_for_status()
        return response.json()["message"]["content"]


class GeminiClient:
    """Model Gemini qua cổng tương thích OpenAI. Gói miễn phí giới hạn số lượt gọi mỗi phút / mỗi ngày,
    nên client tự giãn cách giữa các lần gọi và chờ rồi thử lại khi bị từ chối (mã lỗi 429)."""

    URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

    def __init__(self, model: str | None = None, requests_per_minute: int = 10, max_retries: int = 5):
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
        self.api_key = os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Chưa có biến môi trường GEMINI_API_KEY (tạo key miễn phí ở aistudio.google.com).")
        self.min_interval = 60 / requests_per_minute
        self.max_retries = max_retries
        self._last_call = 0.0
        self.last_model_version = ""

    @property
    def name(self) -> str:
        return self.model

    def version(self) -> str:
        # Tên kiểu "...-latest" có thể trỏ sang bản mới; bản thật được ghi lại trong last_model_version.
        return "api"

    def complete_json(self, messages: list[dict], schema: dict) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "tra_loi", "schema": schema}},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            response = requests.post(self.URL, json=body, headers=headers, timeout=120)
            if response.status_code == 429:  # quá giới hạn lượt gọi: chờ lâu dần rồi thử lại
                time.sleep(30 * (attempt + 1))
                continue
            response.raise_for_status()
            data = response.json()
            self.last_model_version = data.get("model", "")
            return data["choices"][0]["message"]["content"]
        raise RuntimeError("Gemini từ chối liên tục (hết lượt miễn phí?). Chạy lại sau: phần đã xong nằm trong cache.")


def parse_answer(raw: str) -> dict:
    """Đọc câu trả lời JSON của model và chuẩn hoá.

    Model nhỏ đôi khi trả JSON hỏng hoặc thiếu trường. Thay vì làm hỏng cả lượt chạy,
    ta đánh dấu ket_luan = "loi" và đếm riêng tỉ lệ lỗi trong báo cáo.
    """
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"ket_luan": "loi", "loai": "", "xac_suat_lua_dao": None, "bang_chung": []}

    verdict = data.get("ket_luan")
    if verdict not in VERDICTS:
        verdict = "loi"

    probability = _clamp_probability(data.get("xac_suat_lua_dao"))
    evidence = data.get("bang_chung") or []
    evidence = [str(q).strip() for q in evidence if str(q).strip()][:2]

    return {"ket_luan": verdict, "loai": str(data.get("loai", "")), "xac_suat_lua_dao": probability,
            "bang_chung": evidence}


def _clamp_probability(value) -> float | None:
    """Ép xác suất về khoảng 0–100. Không phải số (thiếu, chữ...) thì trả về None."""
    if not isinstance(value, (int, float)):
        return None
    return min(max(float(value), 0.0), 100.0)


def cache_key(model: str, model_version: str, variant: str, text: str) -> str:
    raw = json.dumps([model, model_version, PROMPT_VERSION, variant, text], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ResponseCache:
    """Cache dạng JSONL: mỗi dòng là một câu trả lời. Ghi thêm từng dòng nên dừng giữa chừng không mất dữ liệu."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.records = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        self.records[record["key"]] = record

    def get(self, key: str) -> dict | None:
        return self.records.get(key)

    def put(self, record: dict) -> None:
        self.records[record["key"]] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass
class Answer:
    ket_luan: str
    loai: str
    xac_suat_lua_dao: float | None
    bang_chung: list[str]
    seconds: float
    from_cache: bool


def ask(client, cache: ResponseCache, model_version: str, text: str, variant: str = "co_phong_thu") -> Answer:
    """Hỏi model về một tin nhắn: lấy từ cache nếu đã hỏi rồi, chưa thì gọi model và lưu lại."""
    key = cache_key(client.name, model_version, variant, text)
    record = cache.get(key)
    from_cache = record is not None
    if record is None:
        start = time.time()
        raw = client.complete_json(build_messages(text, variant), ANSWER_SCHEMA)
        record = {"key": key, "model": client.name, "model_version": model_version,
                  "prompt_version": PROMPT_VERSION, "variant": variant, "raw": raw,
                  "seconds": round(time.time() - start, 2)}
        cache.put(record)
    parsed = parse_answer(record["raw"])
    return Answer(**parsed, seconds=record["seconds"], from_cache=from_cache)
