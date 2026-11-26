"""Launch a Kaggle kernel exactly once, when a GPU slot is free. Safe to run repeatedly (cron).

    KAGGLE_API_TOKEN=... python deploy/kaggle/launch_once.py deploy/kaggle/video-large
"""
import json
import subprocess
import sys
from pathlib import Path

folder = Path(sys.argv[1])
kernel_id = json.loads((folder / "kernel-metadata.json").read_text())["id"]


def kaggle(*args):
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


status = kaggle("kernels", "status", kernel_id)
if "has status" in status:
    print(f"{kernel_id} already launched ({status.split('has status')[-1].strip()}). Nothing to do.")
    sys.exit(0)

out = kaggle("kernels", "push", "-p", str(folder))
print(out)
if "successfully pushed" in out:
    print("Launched", kernel_id)
elif "GPU session" in out:
    print("No free GPU slot yet; will retry on the next run.")
else:
    sys.exit(1)
