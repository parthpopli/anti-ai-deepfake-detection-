---
title: DeepShield
emoji: 🛡️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: Multimodal deepfake detection for image, video and audio
---

# DeepShield

Detects AI-generated or manipulated **images, videos and audio**.

- Image: ResNet18 CNN
- Video: face crops → EfficientNet-B0 + BiLSTM with attention
- Audio: Mel-spectrogram → CNN + LSTM

API docs at `/docs`. Source: https://github.com/parthpopli/anti-ai-deepfake-detection-
