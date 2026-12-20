import hashlib
from pathlib import Path

from vllm_cdna2.io import digest, read, sha

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
MINI = "thinkingmachines/Inkling-2-Mini"
MISTRAL5 = {
    "nano": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "flash": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
}


def models():
    return {item["id"]: item for item in read(DATA / "models.lock.json")["models"]}


def model_shape(item):
    config = item["config"].get("text_config", item["config"])
    if item.get("id") in MISTRAL5.values():
        moe = config["moe"]
        return dict(
            hidden=config["dim"],
            latent=moe["expert_latent_dim"],
            intermediate=moe["expert_hidden_dim"],
            experts=moe["num_experts"],
            topk=moe["num_experts_per_tok"],
            loop_passes=1,
            shared_intermediate=moe["num_shared_experts"] * moe["expert_hidden_dim"],
        )
    return {
        "hidden": config["hidden_size"],
        "intermediate": config.get("moe_intermediate_size", config["intermediate_size"]),
        "experts": config.get("n_routed_experts", config.get("num_experts")),
        "topk": config["num_experts_per_tok"],
        "shared_intermediate": config.get("shared_intermediate_size", 0),
        "loop_passes": (config.get("loop_config") or {}).get("num_passes", 1),
    }


def git_blob_id(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def checkpoint_check(directory, hash_weights=False):
    model = models()[MINI]
    missing = []
    for entry in model["files"]:
        name = entry["name"]
        if name.startswith(".") or name == "mtp.safetensors" or name.endswith((".md", ".png", ".jpg")):
            continue
        target = Path(directory) / name
        if not target.is_file() or target.stat().st_size != entry["size"]:
            missing.append(name)
        elif hash_weights and entry["sha256"] and sha(target) != entry["sha256"]:
            missing.append(name + " (SHA-256 mismatch)")
        elif entry["git_blob"] and not entry["sha256"] and (hash_weights or name == "hf_quant_config.json"):
            if git_blob_id(target.read_bytes()) != entry["git_blob"]:
                missing.append(name + " (Git blob mismatch)")
    return missing


def checkpoint_identity(directory):
    """Detect changes to a snapshot after its full planning-time hash check."""
    root = Path(directory)
    entries = {}
    for item in models()[MINI]["files"]:
        name = item["name"]
        if name.startswith(".") or name == "mtp.safetensors" or name.endswith((".md", ".png", ".jpg")):
            continue
        path = root / name
        stat = path.stat()
        entries[name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return digest(entries)
