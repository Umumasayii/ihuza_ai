"""Deploy dist/hf_space/ to a Hugging Face Docker Space (creates the Space if needed).

One-time setup (you do this; the script never sees your password or token):
    pip install huggingface_hub
    hf auth login            # paste a token with "write" access from huggingface.co/settings/tokens

Deploy / redeploy:
    python -m ihuza.pipeline.make_space
    python -m ihuza.pipeline.deploy_space YOUR-HF-USERNAME/ihuza-ai

Hugging Face then builds the Dockerfile (a few minutes). The app appears at
https://huggingface.co/spaces/YOUR-HF-USERNAME/ihuza-ai
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "dist" / "hf_space"


def main():
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        raise SystemExit("usage: python -m ihuza.pipeline.deploy_space <hf-username>/<space-name>")
    repo_id = sys.argv[1]
    if not (BUNDLE / "Dockerfile").exists():
        raise SystemExit("dist/hf_space missing: run python -m ihuza.pipeline.make_space first")
    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()["name"]          # fails clearly if not logged in
    print(f"logged in as {who}; deploying to space {repo_id} ...")
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(BUNDLE), repo_id=repo_id, repo_type="space",
                      commit_message="Deploy Ihuza AI")
    print(f"uploaded. Build logs and app: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
