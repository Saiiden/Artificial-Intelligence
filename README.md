# Whisper Transcribe

A CLI tool for transcribing audio and video files using Faster Whisper.

## Features

- **Multiple output formats:** TXT, SRT, VTT, JSON, CSV
- **Batch processing:** Transcribe entire directories at once
- **Configuration file:** Save default settings in YAML (`~/.config/whisper/transcribe.yaml`)
- **Interactive mode:** Guided prompts for transcription settings
- **Model management:** Download, list, and remove Whisper models
- **Rich terminal output:** Color-coded progress and status messages
- **VAD filtering:** Built-in voice activity detection to skip silence
- **Video support:** Automatically extracts audio from video files via ffmpeg

## Requirements

- Python 3.8+
- ffmpeg (required for video files)

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

## Installation

```bash
pip install faster-whisper tqdm pyyaml rich huggingface_hub
```

## Usage

### Transcribe a single file

```bash
python3 whisper2.py transcribe audio.mp3
python3 whisper2.py transcribe video.mp4 -f srt
python3 whisper2.py transcribe audio.wav -f json --print-live
```

### Batch process a directory

```bash
python3 whisper2.py transcribe /path/to/videos -o ./transcripts -f json
```

### Interactive mode

```bash
python3 whisper2.py transcribe --interactive
```

### Model management

```bash
# List downloaded models
python3 whisper2.py models list

# Download a model (stored in ./models/)
python3 whisper2.py models download medium

# Remove a model (accepts bare size name or full name)
python3 whisper2.py models remove tiny
python3 whisper2.py models remove faster-whisper-tiny
```

### Configuration

```bash
# Create config file at ~/.config/whisper/transcribe.yaml
python3 whisper2.py config init

# Show current config
python3 whisper2.py config show

# Set a config value
python3 whisper2.py config set device cuda
python3 whisper2.py config set output_format srt
```

## Transcribe Options

| Option | Description | Default |
|--------|-------------|---------|
| `input` | Path to audio/video file or directory | Prompted if omitted |
| `-o, --output` | Output file (single) or directory (batch) | Auto-generated |
| `-m, --model` | Path to Whisper model directory | `./models/faster-whisper-medium` |
| `-d, --device` | Device: `cpu`, `cuda`, `auto` | `cpu` |
| `-f, --format` | Output format: `txt`, `srt`, `vtt`, `json`, `csv` | `txt` |
| `-c, --compute-type` | Precision: `int8`, `float16`, `float32` | `int8` |
| `-b, --beam-size` | Beam size for decoding | `5` |
| `--no-vad` | Disable voice activity detection | VAD enabled |
| `--print-live` | Print each segment as it is transcribed | Off |
| `--keep-temp` | Keep temporary WAV extracted from video | Deleted |
| `--interactive` | Run in interactive guided mode | Off |
| `--config` | Path to a custom YAML config file | `~/.config/whisper/transcribe.yaml` |

## Output Formats

| Format | Description |
|--------|-------------|
| `txt` | Plain text with timestamps, plus a clean timestampless copy at the end |
| `srt` | SubRip subtitles — compatible with most video players |
| `vtt` | WebVTT subtitles — for use in web players |
| `json` | Full JSON with metadata (source, duration, language, transcription time) and all segments |
| `csv` | CSV with `start`, `end`, `text` columns — handles embedded quotes and newlines correctly |

## Model Sizes

Models are downloaded from HuggingFace and stored in `./models/` by default.

| Size | HuggingFace Repo | Notes |
|------|-----------------|-------|
| `tiny` | `Systran/faster-whisper-tiny` | Fastest, least accurate |
| `base` | `Systran/faster-whisper-base` | |
| `small` | `Systran/faster-whisper-small` | |
| `medium` | `Systran/faster-whisper-medium` | Default |
| `large` | `Systran/faster-whisper-large-v3` | Slowest, most accurate |

## Supported File Formats

**Audio:** `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`, `.wma`

**Video:** `.mp4`, `.avi`, `.mkv`, `.mov`, `.wmv`, `.flv`, `.webm`, `.m4v`, `.mpg`, `.mpeg`

## Configuration File

Running `config init` creates `~/.config/whisper/transcribe.yaml` with these defaults:

```yaml
model_path: models/faster-whisper-medium
device: cpu
output_format: txt
output_dir: ./transcripts
compute_type: int8
beam_size: 5
vad_filter: true
```

CLI flags always override config file values.

## Examples

```bash
# Transcribe with GPU, large model, SRT output
python3 whisper2.py transcribe lecture.mp4 -d cuda -m ./models/faster-whisper-large -f srt

# Batch transcribe a folder to JSON, keep temp audio files
python3 whisper2.py transcribe ./recordings -o ./out -f json --keep-temp

# Use a custom config file
python3 whisper2.py transcribe audio.mp3 --config ./my-config.yaml
```
