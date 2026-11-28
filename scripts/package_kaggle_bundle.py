"""Stage minimal repo bundle for Kaggle (`dophucvuha/vn-gatetrack-code`) cleanly."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def stage_kaggle_code_dataset(
    *,
    repo_root: Path,
    out_dir: Path,
    dataset_id: str = "dophucvuha/vn-gatetrack-code",
    title: str = "VN GateTrack Code Bundle",
) -> Path:
    """Copy `app/`, `configs/`, `scripts/`, `eval/` cleanly and write `dataset-metadata.json`."""
    resolved_out = out_dir.resolve()
    resolved_repo = repo_root.resolve()
    if resolved_out == resolved_repo or resolved_repo.is_relative_to(resolved_out) or resolved_out.is_relative_to(resolved_repo):
        raise ValueError(f"Unsafe Kaggle bundle output path '{resolved_out}' overlaps repo '{resolved_repo}'.")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        ("app/core", "app/core"),
        ("configs/traffic", "configs/traffic"),
        ("scripts", "scripts"),
        ("eval", "eval"),
    ]
    for src_rel, dst_rel in include_dirs:
        src = repo_root / src_rel
        dst = out_dir / dst_rel
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "runs"),
        )
        # Ensure packages remain importable cleanly
        init_parent = out_dir / dst_rel.split("/")[0] / "__init__.py"
        if not init_parent.exists():
            init_parent.write_text("", encoding="utf-8")

    # Copy top-level __init__.py if present
    for pkg in ("app", "eval", "scripts"):
        p_init = out_dir / pkg / "__init__.py"
        if not p_init.exists():
            p_init.write_text("", encoding="utf-8")

    meta = {
        "title": title,
        "id": dataset_id,
        "licenses": [{"name": "MIT"}],
    }
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage minimal VN GateTrack code bundle for Kaggle dataset upload")
    parser.add_argument("--out", required=True, help="Staging directory for Kaggle dataset")
    parser.add_argument("--dataset-id", default="dophucvuha/vn-gatetrack-code")
    args = parser.parse_args()

    out_dir = stage_kaggle_code_dataset(
        repo_root=Path(__file__).resolve().parent.parent,
        out_dir=Path(args.out),
        dataset_id=args.dataset_id,
    )
    print(f"Staged Kaggle code dataset at: {out_dir}")


if __name__ == "__main__":
    main()
