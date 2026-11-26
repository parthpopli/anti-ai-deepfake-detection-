"""Deploy backend + built frontend to a Hugging Face Space (free CPU, Docker SDK).

    cd frontend && npm run build && cd ..
    set HF_TOKEN=hf_...            (PowerShell: $env:HF_TOKEN="hf_...")
    python deploy/deploy_hf.py [--space deepshield]

Re-running it pushes a new version; the Space rebuilds automatically.
"""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"


def assemble(target: Path):
    for f in BACKEND.glob("*.py"):
        if f.name != "smoke_test.py":
            shutil.copy(f, target)
    shutil.copytree(BACKEND / "models", target / "models", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(BACKEND / "samples", target / "samples")
    (target / "weights").mkdir()
    for f in BACKEND.glob("weights/*"):
        if f.suffix in {".pth", ".onnx"} and "old" not in f.name:
            shutil.copy(f, target / "weights")
    dist = ROOT / "frontend" / "dist"
    if not (dist / "index.html").exists():
        raise SystemExit("Build the frontend first: cd frontend && npm run build")
    shutil.copytree(dist, target / "static")
    for f in (ROOT / "deploy" / "huggingface").iterdir():
        shutil.copy(f, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", default="deepshield")
    args = parser.parse_args()

    api = HfApi(token=os.environ["HF_TOKEN"])
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.space}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        assemble(Path(tmp))
        api.upload_folder(folder_path=tmp, repo_id=repo_id, repo_type="space",
                          commit_message="Deploy DeepShield", delete_patterns=["*.py", "models/**", "static/**", "samples/**", "weights/**"])
    print(f"Deployed: https://huggingface.co/spaces/{repo_id}")
    print(f"App URL:  https://{user}-{args.space}.hf.space")


if __name__ == "__main__":
    main()
