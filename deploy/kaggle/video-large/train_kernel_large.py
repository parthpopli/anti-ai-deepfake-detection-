# Runs on Kaggle GPU: clone repo -> extract faces from FaceForensics++ -> train -> /kaggle/working/video_model.pth
import glob, os, shutil, subprocess

def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

run("nvidia-smi --query-gpu=name,memory.total --format=csv || true")
run("rm -rf /tmp/project && git clone -q https://github.com/parthpopli/anti-ai-deepfake-detection-.git /tmp/project")
os.chdir("/tmp/project")

roots = glob.glob("/kaggle/input/**/FaceForensics++_C23", recursive=True)
data = roots[0] if roots else "/kaggle/input"
print("data root:", data, flush=True)

run(f"python training/extract_faces.py --data-root '{data}' --out /tmp/faces "
    f"--max-per-source 600 --workers {os.cpu_count()}")
shutil.copy("/tmp/faces/manifest.csv", "/kaggle/working/manifest.csv")
run("python training/train_video.py --faces /tmp/faces --out /kaggle/working/video_model.pth "
    "--epochs 14 --patience 5 --batch-size 8 --num-frames 8 --eval-frames 16 --workers 4")
run("ls -la /kaggle/working")
