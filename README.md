# Manhwa Video Bot

Converts webtoon/manhwa chapter PDFs into 16:9 Hindi dubbed/recap MP4 videos with bubble-tracking camera scroll, `libass` Devanagari captions, optional BGM mixing, and 2 GB Telegram upload support.

## Quick Run on Kaggle (Fast CPU/GPU)

Add your keys in **Kaggle Secrets** (`BOT_TOKEN`, `API_ID`, `API_HASH`, `ALLOWED_USER_IDS`) and run this in a single Kaggle cell (enable Internet in Settings):

```python
import os
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
for k in ("BOT_TOKEN", "API_ID", "API_HASH", "ALLOWED_USER_IDS"):
    os.environ[k] = secrets.get_secret(k)

os.environ["LLM_PROVIDER"] = "ocr"
os.environ["OCR_MIN_SCORE"] = "0.62"
os.environ["VIDEO_MODE"] = "dialogue"
os.environ["VOICE_MODEL"] = "hi-IN-SwaraNeural"
os.environ["VOICE_RATE"] = "+0%"
os.environ["VIDEO_WIDTH"] = "1920"
os.environ["VIDEO_HEIGHT"] = "1080"

!apt-get -qq update && apt-get -qq install -y ffmpeg fonts-noto-core
!rm -rf Manhwa-video-bot && git clone https://github.com/Nitesh99390/Manhwa-video-bot.git
!pip -q install -r Manhwa-video-bot/requirements.txt
!python Manhwa-video-bot/recap_bot.py
```

## Telegram Commands
- `/start` — Help
- `/mode dialogue` or `/mode recap` — Switch mode live
- `/voice swara` / `/voice madhur` / `/voice dual` — Switch voice live
- `/status` — Check queue
- `/cancel` — Cancel current/queued job
