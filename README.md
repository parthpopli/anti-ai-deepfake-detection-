# Anti-AI Deepfake Detection System

Detects deepfakes in **images, videos and audio** with deep learning.
FastAPI backend + React (Vite) frontend.

| Media | Model | Input |
|-------|-------|-------|
| Image | ResNet18 (ImageNet pretrained) | 224×224 image |
| Video | **EfficientNet-B0 + BiLSTM + attention** | 16 face crops (224×224) per video |
| Audio | CNN + LSTM | 128-band Mel spectrogram |

## Project layout

```
backend/
  main.py            FastAPI app (POST /predict)
  predict.py         loads models once, runs inference
  preprocess.py      file -> tensor for each media type
  face_utils.py      face detection + cropping (shared with training)
  models/            image_cnn.py, video_model.py, audio_cnn_lstm.py
  weights/           *.pth model weights (not in git)
  smoke_test.py      quick sanity check
training/
  extract_faces.py   videos -> face crops + manifest.csv
  train_video.py     train the video model (GPU)
  train_image.py     train the image model
  train_audio.py     train the audio model
notebooks/
  train_video_colab.ipynb   end-to-end Kaggle -> Colab -> weights
frontend/            React UI
```

## Run locally

```powershell
# backend
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload

# frontend (second terminal)
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Train the video model (Google Colab)

1. Push this repo to GitHub.
2. Open `notebooks/train_video_colab.ipynb` in Colab (File → Upload notebook, or open from GitHub), select a **T4 GPU** runtime.
3. Add your Kaggle API key (Colab Secrets `KAGGLE_USERNAME` / `KAGGLE_KEY`, or upload `kaggle.json`).
4. Run all cells. It downloads FaceForensics++ (or Celeb-DF), extracts faces, trains, and saves `video_model.pth` to Google Drive.
5. Copy `video_model.pth` into `backend/weights/`.

### Why the video model works this way

* **Face crops at train and test time.** Deepfake artifacts live on the face. The backend uses the same
  `face_utils.py` as training, so the model sees identical input when predicting.
* **The backbone is fine-tuned**, not frozen, so it learns manipulation artifacts rather than generic ImageNet features.
* **Identity-grouped split.** The same person never appears in both train and test, so the score is honest.
* **Class-balanced loss, AUC model selection, augmentation, mixed precision.**
