# Recap & Dubbing Video Bot (v2 Pro)

Send the bot a chapter PDF (webtoon/manhwa, each page one tall image). It supports two modes:

- **`dialogue` (default):** Cuts panels across page breaks, reads every speech bubble with Gemini (plus speaker gender & vertical position), translates to Hindi via free Google Translate, voices male/female lines with Edge TTS (`Madhur` + `Swara`), tracks each bubble with smooth scrolling, mixes optional BGM, and burns Devanagari captions (`libass` + HarfBuzz).
- **`recap`:** Gemini writes an energetic YouTube-style Hinglish recap in Devanagari and renders a narrated 16:9 video.

Telegram commands: `/start`, `/mode` (`dialogue` / `recap`), `/voice` (`dual` / `madhur` / `swara`), `/status`, `/cancel`.
CLI (without Telegram): `venv/bin/python make_video.py chapter.pdf --mode dialogue --bgm ./bgm/`

## Install on Ubuntu (Oracle Cloud VM)

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip ffmpeg fonts-noto-core
cd ~/recap-bot
python3 -m venv venv
venv/bin/pip install -r requirements.txt
cp .env.example .env && nano .env && chmod 600 .env
```

`fonts-noto-core` provides `Noto Sans Devanagari` so Hindi captions render cleanly.

## Test & Run

```bash
# Offline end-to-end test (no API keys needed)
venv/bin/python test_pipeline.py

# Run foreground once to verify
venv/bin/python recap_bot.py

# Run as systemd service
sudo cp recap-bot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now recap-bot
journalctl -u recap-bot -f
```

## Key `.env` Tuning

- `VIDEO_MODE=dialogue` or `recap` (also switchable live via `/mode`)
- `FEMALE_VOICE=hi-IN-SwaraNeural` (leave empty to use Madhur for everyone, or switch live via `/voice`)
- `BGM_PATH=/home/ubuntu/recap-bot/bgm` (single audio file or folder of `.mp3`/`.wav` tracks), `BGM_VOLUME=0.12`
- `OUTRO_TEXT=अगला चैप्टर जल्दी आएगा, सब्सक्राइब कर लेना!` (works in both `dialogue` and `recap` modes)
- On a 1 GB VM, set `VIDEO_WIDTH=1280` and `VIDEO_HEIGHT=720`.
