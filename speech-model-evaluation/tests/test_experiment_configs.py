"""Generated experiment configs must copy the base config, changing only the
overridden keys and preserving the multi-line prompt blocks verbatim.

ruamel round-trip may cosmetically normalize untouched lines (boolean casing,
trailing whitespace), which does not change the parsed config. The tests
therefore assert (a) the raw prompt blocks are byte-identical and (b) the
parsed config differs from the base only at the overridden paths.
"""

import copy
import re
import sys
from pathlib import Path

import yaml

# Import the scripts straight from their directory (they are run by path, not
# as package modules) so the test does not drag in speechllm/__init__'s heavy
# runtime dependencies.
EVAL_DIR = Path(__file__).parent.parent / "speechllm" / "evaluation"
sys.path.insert(0, str(EVAL_DIR))
from run_all_experiments import write_config  # noqa: E402
from run_bias_list_experiment import write_size_config  # noqa: E402

BASE_CONFIG = Path(__file__).parent.parent / "speechllm" / "config" / "config.yaml"

WRITE_CONFIG_OVERRIDES = {
    ("speechllm", "model"): "test/model",
    ("evaluation", "use_context"): True,
    ("evaluation", "phoneme_prompt"): True,
    ("evaluation", "nwer_threshold"): 0.1,
    ("evaluation", "evaluation_folder"): "/tmp/eval/baseline",
    ("retrieval", "use_retrieval"): False,
}
SIZE_CONFIG_OVERRIDES = {
    ("retrieval", "use_retrieval"): True,
    ("retrieval", "faiss_index_path"): "/tmp/index/bias_5k/sonar_faiss_index.bin",
    ("retrieval", "projection_dir"): "/tmp/heads",
    ("retrieval", "retrieval_log_path"): "/tmp/retrieval_log_bias_5k.jsonl",
    ("retrieval", "num_retrieval_actors"): 4,
    ("retrieval", "sonar", "index_output_path"): "/tmp/index/bias_5k/sonar_faiss_index.bin",
    ("evaluation", "use_context"): False,
}


def top_block(text: str, key: str) -> str:
    """Return the raw lines of a top-level ``key:`` block (its indented body)."""
    lines = text.splitlines(keepends=True)
    out, capturing = [], False
    for line in lines:
        if re.match(rf"^{re.escape(key)}:", line):
            capturing = True
            continue
        if capturing and re.match(r"^\S", line):
            break
        if capturing:
            out.append(line)
    return "".join(out)


def whitespace_count(text: str) -> int:
    return sum(c.isspace() for c in text)


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    for path, value in overrides.items():
        node = cfg
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return cfg


def gen_write_config(out):
    write_config(
        str(BASE_CONFIG), str(out), "test/model",
        use_context=True, phoneme_prompt=True,
        evaluation_folder="/tmp/eval/baseline", nwer_threshold=0.1,
    )


def gen_write_size_config(out):
    write_size_config(
        base_config=str(BASE_CONFIG),
        out_path=str(out),
        index_bin="/tmp/index/bias_5k/sonar_faiss_index.bin",
        projection_dir="/tmp/heads",
        retrieval_log_path="/tmp/retrieval_log_bias_5k.jsonl",
        num_retrieval_actors=4,
    )


def test_write_config_only_overrides_change(tmp_path):
    out = tmp_path / "config_context.yaml"
    gen_write_config(out)
    base = yaml.safe_load(BASE_CONFIG.read_text())
    gen = yaml.safe_load(out.read_text())
    assert gen == apply_overrides(base, WRITE_CONFIG_OVERRIDES)


def test_write_size_config_only_overrides_change(tmp_path):
    out = tmp_path / "config_bias_5k.yaml"
    gen_write_size_config(out)
    base = yaml.safe_load(BASE_CONFIG.read_text())
    gen = yaml.safe_load(out.read_text())
    assert gen == apply_overrides(base, SIZE_CONFIG_OVERRIDES)


def test_prompt_blocks_no_extra_whitespace(tmp_path):
    """The raw top-level prompts block must be byte-identical (the regression
    that yaml.safe_dump introduced). Reports whitespace delta on failure."""
    base_text = BASE_CONFIG.read_text()
    for gen_fn in (gen_write_config, gen_write_size_config):
        out = tmp_path / "config.yaml"
        gen_fn(out)
        base_prompts = top_block(base_text, "prompts")
        gen_prompts = top_block(out.read_text(), "prompts")
        delta = whitespace_count(gen_prompts) - whitespace_count(base_prompts)
        assert gen_prompts == base_prompts, (
            f"{gen_fn.__name__}: prompts block changed; "
            f"{delta:+d} whitespace char(s) added"
        )


def test_nested_prompt_scalars_preserved(tmp_path):
    """evaluation.prompts / context_prompts are literal blocks, so string
    equality catches any internal-whitespace change."""
    out = tmp_path / "config_context.yaml"
    gen_write_config(out)
    base = yaml.safe_load(BASE_CONFIG.read_text())
    gen = yaml.safe_load(out.read_text())
    assert gen["evaluation"]["prompts"] == base["evaluation"]["prompts"]
    assert gen["evaluation"]["context_prompts"] == base["evaluation"]["context_prompts"]
