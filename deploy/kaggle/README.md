# Kaggle GPU training

Private Kaggle kernels that clone this repo and train on Kaggle's free GPU.

| Folder | Dataset | Output |
|---|---|---|
| `image/` | CIFAKE (`birdy654/cifake-real-and-ai-generated-synthetic-images`) | `image_model.pth` |
| `video/` | FaceForensics++ C23 (`xdxd003/ff-c23`), 200 videos per fake method | `video_model.pth` |
| `video-large/` | same, 600 per fake method, 14 epochs | `video_model.pth` |

Launch manually: `kaggle kernels push -p deploy/kaggle/video` (needs `KAGGLE_API_TOKEN`).
Fetch results: `kaggle kernels output parthpopli0000/<kernel> -p out/`, then copy the `.pth` into `backend/weights/`.

`.github/workflows/kaggle-train.yml` launches `video-large/` from GitHub Actions once a GPU slot is free
(Kaggle allows 2 concurrent GPU sessions), so it works while the laptop is off.
