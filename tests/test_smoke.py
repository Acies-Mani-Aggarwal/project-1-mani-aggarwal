from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import cache_key
from app.main import app


def test_health() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_settings_have_safe_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_timeout_seconds > 0
    assert settings.llm_max_retries >= 0


def test_cache_key_is_stable_and_order_independent() -> None:
    a = cache_key(model="m", prompt="hi", temperature=0.0)
    b = cache_key(temperature=0.0, prompt="hi", model="m")
    assert a == b
    assert a != cache_key(model="m", prompt="hello", temperature=0.0)


def test_complete_uses_cache_on_second_call(tmp_path, monkeypatch) -> None:
    from app import llm
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    calls = []

    def fake_provider(request, settings):
        calls.append(request)
        return llm.LLMResult(text="hello", input_tokens=3, output_tokens=1)

    monkeypatch.setattr(llm, "_call_provider", fake_provider)
    first = llm.complete("hi")
    second = llm.complete("hi")
    get_settings.cache_clear()

    assert len(calls) == 1
    assert first.text == second.text == "hello"
    assert not first.cached and second.cached
