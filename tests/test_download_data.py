from src.download_data import download


class FakeResponse:
    content = b"du lieu"

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self):
        self.urls = []

    def get(self, url, timeout):
        self.urls.append(url)
        return FakeResponse()


def test_download_writes_file_once(tmp_path):
    session = FakeSession()
    path = tmp_path / "raw" / "test.jsonl"
    download("https://example.com/test.jsonl", path, session=session)
    download("https://example.com/test.jsonl", path, session=session)  # lần 2: đã có file, không tải lại
    assert path.read_bytes() == b"du lieu"
    assert len(session.urls) == 1
