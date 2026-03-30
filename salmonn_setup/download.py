import os

from huggingface_hub import snapshot_download


def download_all(base_dir="./models"):
    os.makedirs(base_dir, exist_ok=True)

    paths = {
        "whisper": os.path.join(base_dir, "whisper"),
        "beats": os.path.join(base_dir, "beats"),
        "vicuna": os.path.join(base_dir, "vicuna"),
        "salmonn": os.path.join(base_dir, "salmonn"),
    }

    # Hugging Face models
    snapshot_download("openai/whisper-large-v2", local_dir=paths["whisper"])
    snapshot_download("lmsys/vicuna-7b-v1.5", local_dir=paths["vicuna"])
    snapshot_download("tsinghua-ee/SALMONN-7B", local_dir=paths["salmonn"])

    # BEATs checkpoint (OneDrive)
    os.makedirs(paths["beats"], exist_ok=True)
    beats_file = os.path.join(
        paths["beats"], "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"
    )

    if not os.path.exists(beats_file):
        raise RuntimeError(
            "BEATs checkpoint missing.\n"
            "Download manually from:\n"
            "https://github.com/microsoft/unilm/tree/master/beats\n"
            "and place it at:\n"
            f"{beats_file}"
        )
    print("All models downloaded.")
    return paths
