import pytest

from ragbench import Settings, load_settings


def test_defaults_when_nothing_set(tmp_path):
    assert load_settings({}, dotenv=tmp_path / ".env") == Settings(
        target_url="http://localhost:8000",
        api_key="",
        collection="eval",
        k=5,
        judge_base_url="https://api.openai.com/v1",
        judge_model="gpt-4o-mini",
        judge_api_key="",
    )


def test_reads_env_and_strips_trailing_slash(tmp_path):
    env = {"RAGBENCH_TARGET_URL": "http://rag:9000/", "RAGBENCH_K": "3", "RAGBENCH_API_KEY": "s"}
    settings = load_settings(env, dotenv=tmp_path / ".env")
    assert (settings.target_url, settings.k, settings.api_key) == ("http://rag:9000", 3, "s")


def test_dotenv_is_read_and_real_env_wins(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# comment\n\nRAGBENCH_COLLECTION=docs\n"
        "export RAGBENCH_JUDGE_MODEL='llama3'\nRAGBENCH_K=7\nRAGBENCH_API_KEY=\n"
    )
    settings = load_settings({"RAGBENCH_K": "2"}, dotenv=dotenv)
    assert settings.collection == "docs"
    assert settings.judge_model == "llama3"
    assert settings.k == 2
    assert settings.api_key == ""


def test_dotenv_in_working_directory_by_default(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("RAGBENCH_COLLECTION=from-cwd\n")
    monkeypatch.chdir(tmp_path)
    assert load_settings({}).collection == "from-cwd"


@pytest.mark.parametrize("bad", ["0", "-1", "five", "2.5"])
def test_invalid_k_raises_naming_variable(tmp_path, bad):
    with pytest.raises(ValueError, match="RAGBENCH_K"):
        load_settings({"RAGBENCH_K": bad}, dotenv=tmp_path / ".env")
