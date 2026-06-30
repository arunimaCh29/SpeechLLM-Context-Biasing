"""Tests for speech_data_gen.config.config_loader.

Includes regression guards for the shipped config: the prompt block must use
the `prompts`/`critic_*` key scheme the code reads (not `agent_prompts`/`judge_*`),
and the voice-cloning/dataset sections the audio pipeline depends on must exist.
"""

from pathlib import Path

import pytest
import yaml

from speech_data_gen.config.config_loader import (
    Config,
    _resolve_env_vars,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = REPO_ROOT / "src" / "speech_data_gen" / "config" / "config.yaml"

REQUIRED_PROMPT_KEYS = {
    "generator_system",
    "generator_user",
    "critic_system",
    "critic_user",
    "refiner_system",
    "refiner_user",
}


# --- _resolve_env_vars ---------------------------------------------------


def test_resolve_plain_string_unchanged():
    assert _resolve_env_vars("no placeholders here") == "no placeholders here"


def test_resolve_env_var_set(monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "secret123")
    assert _resolve_env_vars("${MY_TOKEN}") == "secret123"


def test_resolve_env_var_unset_no_default():
    assert _resolve_env_vars("${DEFINITELY_UNSET_VAR_XYZ}") == ""


def test_resolve_env_var_default_used_when_unset():
    assert _resolve_env_vars("${ALSO_UNSET_XYZ:-fallback}") == "fallback"


def test_resolve_env_var_default_ignored_when_set(monkeypatch):
    monkeypatch.setenv("SET_VAR", "real")
    assert _resolve_env_vars("${SET_VAR:-fallback}") == "real"


def test_resolve_recurses_into_dict_and_list(monkeypatch):
    monkeypatch.setenv("K", "v")
    data = {"a": "${K}", "b": ["${K}", 5], "c": 10}
    assert _resolve_env_vars(data) == {"a": "v", "b": ["v", 5], "c": 10}


def test_resolve_non_string_unchanged():
    assert _resolve_env_vars(42) == 42
    assert _resolve_env_vars(None) is None


# --- Config --------------------------------------------------------------


def test_config_accessors_and_get():
    cfg = Config({"prompts": {"x": 1}, "secrets": {"k": "v"}})
    assert cfg.prompts == {"x": 1}
    assert cfg.secrets == {"k": "v"}
    assert cfg["prompts"] == {"x": 1}
    assert cfg.get("missing", "default") == "default"
    assert cfg.raw == {"prompts": {"x": 1}, "secrets": {"k": "v"}}


def test_config_retrieval_defaults_to_empty_dict():
    assert Config({}).retrieval == {}


def test_ensure_directories_creates_paths(tmp_path):
    cfg = Config(
        {
            "paths": {
                "output_dir": str(tmp_path / "out"),
                "output_dataset": str(tmp_path / "d" / "final.jsonl"),
                "intermediate_dir": str(tmp_path / "inter"),
            }
        }
    )
    cfg.ensure_directories()
    assert (tmp_path / "out").is_dir()
    assert (tmp_path / "d").is_dir()  # suffixed path → parent dir created
    assert (tmp_path / "inter").is_dir()


# --- load_config ---------------------------------------------------------


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "nope.yaml"))


def test_load_config_parses_and_resolves_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKEN", "abc")
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(
        "secrets:\n"
        "  api_key: ${TOKEN}\n"
        "paths:\n"
        f"  intermediate_dir: {tmp_path / 'inter'}\n",
        encoding="utf-8",
    )
    cfg = load_config(str(cfg_file))
    assert cfg.secrets["api_key"] == "abc"
    assert (tmp_path / "inter").is_dir()


# --- shipped config regression guards ------------------------------------


def test_shipped_config_uses_prompts_key_not_agent_prompts():
    data = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    assert (
        "prompts" in data
    ), "code reads config.prompts → top-level key must be 'prompts'"
    assert "agent_prompts" not in data


def test_shipped_config_has_required_prompt_keys():
    data = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    missing = REQUIRED_PROMPT_KEYS - set(data["prompts"])
    assert not missing, f"shipped config missing prompt keys: {missing}"


def test_shipped_config_has_voice_cloning_and_dataset():
    data = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    assert data["voice_cloning"]["enabled"] is True
    assert data["dataset"]["voice_clone_samples"]
    assert data["dataset"]["ref_text_samples"]
