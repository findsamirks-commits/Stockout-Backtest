"""Download and checksum verification for FreshRetailNet-50K training parquet."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

DEFAULT_DEST = Path(__file__).resolve().parents[1] / "data" / "train.parquet"


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest for a local dataset file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_train_parquet(dest: Path = DEFAULT_DEST, force: bool = False) -> Path:
    """Fetch `data/train.parquet` from Dingdong-Inc/FreshRetailNet-50K via HF Hub and record checksum."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    checksum_path = dest_path.with_suffix(".parquet.sha256")

    if dest_path.exists() and not force:
        digest = sha256_file(dest_path)
        checksum_path.write_text(f"{digest}  {dest_path.name}\n", encoding="utf-8")
        return dest_path

    from huggingface_hub import hf_hub_download

    cached = Path(
        hf_hub_download(
            repo_id="Dingdong-Inc/FreshRetailNet-50K",
            filename="data/train.parquet",
            repo_type="dataset",
        )
    )
    shutil.copy2(cached, dest_path)
    digest = sha256_file(dest_path)
    checksum_path.write_text(f"{digest}  {dest_path.name}\n", encoding="utf-8")
    return dest_path


def main() -> None:
    path = download_train_parquet()
    digest = sha256_file(path)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Ready: {path} ({size_mb:.1f} MB) | sha256={digest}")


if __name__ == "__main__":
    main()
