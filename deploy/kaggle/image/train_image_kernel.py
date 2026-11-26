import glob, os, subprocess
def run(cmd):
    print("$", cmd, flush=True); subprocess.run(cmd, shell=True, check=True)
run("nvidia-smi --query-gpu=name,memory.total --format=csv || true")
run("rm -rf /tmp/project && git clone -q https://github.com/parthpopli/anti-ai-deepfake-detection-.git /tmp/project")
os.chdir("/tmp/project")
train = [d for d in glob.glob("/kaggle/input/**/train", recursive=True) if os.path.isdir(d + "/REAL")][0]
test = os.path.join(os.path.dirname(train), "test")
print("train:", train, "test:", test, flush=True)
run(f"python training/train_image.py --train '{train}' --test '{test}' --out /kaggle/working/image_model.pth "
    f"--epochs 5 --batch-size 128 --workers {os.cpu_count()}")
run("ls -la /kaggle/working")
