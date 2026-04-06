from faster_whisper import WhisperModel
from tqdm import tqdm
import time
from pathlib import Path
import subprocess
import sys
import json
import csv
import argparse
from typing import List, Dict, Optional
import os
import yaml
import io
from huggingface_hub import snapshot_download
from rich.console import Console
from rich.theme import Theme

custom_theme = Theme(
    {
        "info": "cyan",
        "success": "green",
        "warning": "yellow",
        "error": "red bold",
    }
)
console = Console(theme=custom_theme)

AUDIO_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
VIDEO_FORMATS = {
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".wmv",
    ".flv",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
}
SUPPORTED_FORMATS = AUDIO_FORMATS | VIDEO_FORMATS

CONFIG_DIR = Path.home() / ".config" / "whisper"
DEFAULT_CONFIG = CONFIG_DIR / "transcribe.yaml"
DEFAULT_MODEL_DIR = Path("./models")


def format_srt(transcripts: List[Dict], language: str = "en") -> str:
    """Format transcripts as SRT subtitle file."""
    output = []
    for i, seg in enumerate(transcripts, 1):
        start = format_timestamp_srt(seg["start"])
        end = format_timestamp_srt(seg["end"])
        output.append(f"{i}\n{start} --> {end}\n{seg['text']}\n")
    return "\n".join(output)


def format_timestamp_srt(seconds: float) -> str:
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_vtt(transcripts: List[Dict], language: str = "en") -> str:
    """Format transcripts as WebVTT subtitle file."""
    output = ["WEBVTT", ""]
    for seg in transcripts:
        start = format_timestamp_vtt(seg["start"])
        end = format_timestamp_vtt(seg["end"])
        output.append(f"{start} --> {end}")
        output.append(seg["text"])
        output.append("")
    return "\n".join(output)


def format_timestamp_vtt(seconds: float) -> str:
    """Convert seconds to VTT timestamp format (HH:MM:SS.mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def format_json(transcripts: List[Dict], metadata: Dict) -> str:
    """Format transcripts as JSON."""
    data = {"metadata": metadata, "segments": transcripts}
    return json.dumps(data, indent=2, ensure_ascii=False)


def format_csv(transcripts: List[Dict]) -> str:
    """Format transcripts as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["start", "end", "text"])
    for seg in transcripts:
        writer.writerow([seg["start"], seg["end"], seg["text"]])
    return buf.getvalue()


def save_transcript(
    transcripts: List[Dict], output_file: str, format: str, metadata: Dict
):
    """Save transcript in the specified format."""
    format = format.lower()

    if format == "txt":
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"Transcript: {metadata.get('source', 'unknown')}\n")
            f.write(f"Duration: {metadata.get('duration', 0):.2f}s\n")
            f.write(f"Language: {metadata.get('language', 'unknown')}\n")
            f.write(
                f"Transcription time: {metadata.get('transcription_time', 0):.2f}s\n"
            )
            f.write("=" * 80 + "\n\n")
            for seg in transcripts:
                f.write(f"[{seg['start']:.2f}s - {seg['end']:.2f}s]\n")
                f.write(f"{seg['text']}\n\n")
            f.write("\n" + "=" * 80 + "\n")
            f.write("PLAIN TEXT (no timestamps):\n")
            f.write("=" * 80 + "\n\n")
            f.write(" ".join(seg["text"] for seg in transcripts))

    elif format == "srt":
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(format_srt(transcripts, metadata.get("language", "en")))

    elif format == "vtt":
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(format_vtt(transcripts, metadata.get("language", "en")))

    elif format == "json":
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(format_json(transcripts, metadata))

    elif format == "csv":
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(format_csv(transcripts))

    else:
        raise ValueError(f"Unsupported format: {format}")


def extract_audio_from_video(
    video_file: str, output_audio: str = "temp_audio.wav"
) -> str:

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-i",
                video_file,
                "-vn",  # No video
                "-acodec",
                "pcm_s16le",  # Audio codec
                "-ar",
                "16000",  # Sample rate
                "-ac",
                "1",  # Mono
                "-y",  # Overwrite output
                output_audio,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        console.print(f"[success]✓ Audio extracted to: {output_audio}[/]")
        return output_audio

    except subprocess.CalledProcessError as e:
        print(f"Error extracting audio: {e.stderr}")
        raise
    except FileNotFoundError:
        print("Error: ffmpeg not found. Please install ffmpeg:")
        print("  Ubuntu/Debian: sudo apt install ffmpeg")
        print("  macOS: brew install ffmpeg")
        print("  Windows: Download from https://ffmpeg.org/download.html")
        sys.exit(1)


def transcribe_audio(
    audio_file: str,
    model_path: str = "./models/faster-whisper-medium",
    output_file: str = None,
    output_format: str = "txt",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
    print_live: bool = True,
):
    """
    Transcribe audio file with progress bar and save to text file.

    Args:
        audio_file: Path to audio file
        model_path: Path to Whisper model
        output_file: Path to output transcript file (auto-generated if None)
        output_format: Output format (txt, srt, vtt, json, csv)
        device: Device to run on ('cpu', 'cuda', or 'auto')
        compute_type: Computation precision
        beam_size: Beam size for decoding
        vad_filter: Enable voice activity detection
        print_live: Print segments as they're transcribed
    """

    # Auto-generate output filename if not provided
    if output_file is None:
        output_file = Path(audio_file).stem + f"_transcript.{output_format}"

    # Validate input file
    if not Path(audio_file).exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    # Load model
    console.print(f"[info]Loading model from {model_path}...[/]")
    model = WhisperModel(model_path, device=device, compute_type=compute_type)

    # Start transcription
    console.print(f"[info]Transcribing {audio_file}...[/]")
    segments, info = model.transcribe(
        audio_file, beam_size=beam_size, vad_filter=vad_filter
    )

    total_duration = info.duration
    console.print(f"[info]Audio duration: {total_duration:.2f}s[/]")
    console.print(
        f"[info]Language: {info.language} (probability: {info.language_probability:.2f})[/]"
    )

    # Process segments with progress bar
    last_end = 0.0
    start_time = time.time()
    transcripts = []

    with tqdm(
        total=total_duration,
        unit="sec",
        desc="Transcribing",
        bar_format="{l_bar}{bar}| {percentage:6.2f}% [{elapsed} < {remaining}]",
    ) as pbar:
        for segment in segments:
            # Update progress
            delta = segment.end - last_end
            last_end = segment.end
            pbar.update(delta)
            pbar.set_postfix_str(f"@ {segment.end:.2f}s")

            # Store segment with timestamp
            transcripts.append(
                {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                }
            )

            # Print live if enabled
            if print_live:
                print(f"[{segment.start:.2f}s - {segment.end:.2f}s] {segment.text}")

        # Ensure progress bar reaches 100% even if last segment ends before total duration
        if last_end < total_duration:
            pbar.update(total_duration - last_end)

    elapsed = time.time() - start_time

    # Build metadata
    metadata = {
        "source": audio_file,
        "duration": total_duration,
        "language": info.language,
        "transcription_time": elapsed,
    }

    # Save transcript in the specified format
    save_transcript(transcripts, output_file, output_format, metadata)

    console.print(f"\n[success]✓ Transcription complete in {elapsed:.2f}s[/]")
    console.print(f"[success]✓ Saved to: {output_file}[/]")
    console.print(f"[success]✓ Total segments: {len(transcripts)}[/]")

    return transcripts, info


def transcribe_media(
    media_file: str,
    model_path: str = "./models/faster-whisper-medium",
    output_file: str = None,
    output_format: str = "txt",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
    print_live: bool = False,
    cleanup_temp: bool = True,
):
    """
    Transcribe audio or video file automatically.

    Args:
        media_file: Path to audio or video file
        model_path: Path to Whisper model
        output_file: Path to output transcript file (auto-generated if None)
        output_format: Output format (txt, srt, vtt, json, csv)
        device: Device to run on ('cpu', 'cuda', or 'auto')
        compute_type: Computation precision
        beam_size: Beam size for decoding
        vad_filter: Enable voice activity detection
        print_live: Print segments as they're transcribed
        cleanup_temp: Remove temporary audio file if extracted from video

    Returns:
        Tuple of (transcript segments, audio info)
    """

    media_path = Path(media_file)

    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_file}")

    file_ext = media_path.suffix.lower()
    temp_audio = None

    # Determine if we need to extract audio
    if file_ext in VIDEO_FORMATS:
        temp_audio = media_path.stem + "_temp_audio.wav"
        audio_file = extract_audio_from_video(media_file, temp_audio)
    elif file_ext in AUDIO_FORMATS:
        audio_file = media_file
    else:
        raise ValueError(
            f"Unsupported file format: {file_ext}\n"
            f"Supported audio: {', '.join(AUDIO_FORMATS)}\n"
            f"Supported video: {', '.join(VIDEO_FORMATS)}"
        )

    try:
        # Transcribe
        transcripts, info = transcribe_audio(
            audio_file=audio_file,
            model_path=model_path,
            output_file=output_file,
            output_format=output_format,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=vad_filter,
            print_live=print_live,
        )

        return transcripts, info

    finally:
        # Cleanup temporary audio file
        if temp_audio and cleanup_temp and Path(temp_audio).exists():
            Path(temp_audio).unlink()
            console.print(f"[success]✓ Cleaned up temporary file: {temp_audio}[/]")


def get_default_model_path(size: str = "medium") -> str:
    """Get default model path for a given size."""
    return str(DEFAULT_MODEL_DIR / f"faster-whisper-{size}")


def list_models(model_dir: str = None) -> List[str]:
    """List available Whisper models."""
    model_dir = model_dir or str(DEFAULT_MODEL_DIR)
    model_path = Path(model_dir)
    if not model_path.exists():
        return []
    models = []
    for d in model_path.iterdir():
        if d.is_dir():
            models.append(d.name)
    return sorted(models)


def download_model(size: str, model_dir: str = None, device: str = "cpu"):
    """Download a Whisper model (placeholder - uses faster-whisper built-in)."""
    model_dir = model_dir or str(DEFAULT_MODEL_DIR)
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    # Map size to HuggingFace model ID
    model_ids = {
        "tiny": "Systran/faster-whisper-tiny",
        "base": "Systran/faster-whisper-base",
        "small": "Systran/faster-whisper-small",
        "medium": "Systran/faster-whisper-medium",
        "large": "Systran/faster-whisper-large-v3",
    }

    if size not in model_ids:
        raise ValueError(
            f"Unknown model size: {size}. Available: {', '.join(model_ids.keys())}"
        )

    model_id = model_ids[size]
    local_path = model_path / f"faster-whisper-{size}"

    if local_path.exists():
        print(f"Model already exists at {local_path}")
        return str(local_path)

    console.print(f"[info]Downloading {size} model to {local_path}...[/]")
    try:
        snapshot_download(
            repo_id=model_id,
            local_dir=str(local_path),
            local_dir_use_symlinks=False,
        )
        console.print(f"[success]✓ Downloaded {size} model successfully[/]")
        return str(local_path)
    except Exception as e:
        raise RuntimeError(f"Failed to download model: {e}")


def remove_model(model_name: str, model_dir: str = None):
    """Remove a downloaded model."""
    import shutil

    model_dir = model_dir or str(DEFAULT_MODEL_DIR)

    # Normalize name: if user passed a bare size like "medium", expand it
    if not model_name.startswith("faster-whisper-"):
        model_name = f"faster-whisper-{model_name}"

    model_path = Path(model_dir) / model_name

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_name}")

    shutil.rmtree(model_path)
    console.print(f"[success]✓ Removed model: {model_name}[/]")


def load_config(config_path: str = None) -> Dict:
    """Load configuration from YAML file."""
    config_path = config_path or str(DEFAULT_CONFIG)
    config_file = Path(config_path)

    if not config_file.exists():
        return {}

    with open(config_file, "r") as f:
        return yaml.safe_load(f) or {}


def save_config(config: Dict, config_path: str = None):
    """Save configuration to YAML file."""
    config_path = config_path or str(DEFAULT_CONFIG)
    config_file = Path(config_path)

    config_file.parent.mkdir(parents=True, exist_ok=True)

    with open(config_file, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    console.print(f"[success]✓ Configuration saved to {config_file}[/]")


def get_interactive_settings() -> Dict:
    """Get settings interactively from user prompts."""
    console.print("\n[info]=== Whisper Transcribe - Interactive Mode ===[/]\n")

    settings = {}

    # Input type
    console.print("[info]Choose input type:[/]")
    print("  1. Single file")
    print("  2. Directory (batch processing)")
    choice = input("Enter choice [1]: ").strip() or "1"

    if choice == "2":
        settings["batch_mode"] = True
        input_dir = input("Enter directory path: ").strip()
        while not Path(input_dir).is_dir():
            console.print("[error]Invalid directory. Try again.[/]")
            input_dir = input("Enter directory path: ").strip()
        settings["input_dir"] = input_dir
    else:
        settings["batch_mode"] = False
        input_file = input("Enter file path: ").strip()
        while not Path(input_file).exists():
            console.print("[error]File not found. Try again.[/]")
            input_file = input("Enter file path: ").strip()
        settings["input_file"] = input_file

    # Output format
    console.print("\n[info]Choose output format:[/]")
    console.print("  [info]1.[/] txt - Plain text with timestamps")
    console.print("  [info]2.[/] srt - SubRip subtitle")
    console.print("  [info]3.[/] vtt - WebVTT subtitle")
    console.print("  [info]4.[/] json - JSON with metadata")
    console.print("  [info]5.[/] csv - CSV with timestamps")
    choice = input("Enter choice [1]: ").strip() or "1"
    formats = ["txt", "srt", "vtt", "json", "csv"]
    settings["output_format"] = formats[int(choice) - 1]

    # Model size
    console.print("\n[info]Choose model size (larger = more accurate but slower):[/]")
    console.print("  [info]1.[/] tiny   (fastest, least accurate)")
    console.print("  [info]2.[/] base")
    console.print("  [info]3.[/] small")
    console.print("  [info]4.[/] medium (default)")
    console.print("  [info]5.[/] large  (slowest, most accurate)")
    choice = input("Enter choice [4]: ").strip() or "4"
    sizes = ["tiny", "base", "small", "medium", "large"]
    settings["model_size"] = sizes[int(choice) - 1]
    settings["model_path"] = get_default_model_path(settings["model_size"])

    # Device
    console.print("\n[info]Choose device:[/]")
    console.print("  [info]1.[/] cpu")
    console.print("  [info]2.[/] cuda (GPU - faster)")
    choice = input("Enter choice [1]: ").strip() or "1"
    settings["device"] = "cuda" if choice == "2" else "cpu"

    # Output settings
    if settings.get("batch_mode"):
        output_dir = (
            input("\nEnter output directory [./transcripts]: ").strip()
            or "./transcripts"
        )
        settings["output_dir"] = output_dir
    else:
        custom_output = input(
            "\nEnter output filename (or press Enter for auto): "
        ).strip()
        if custom_output:
            settings["output_file"] = custom_output

    # Summary
    console.print("\n[info]=== Settings Summary ===[/]")
    if settings.get("batch_mode"):
        console.print(f"  [info]Input:    [/]Directory: {settings['input_dir']}")
        console.print(
            f"  [info]Output:  [/]{settings['output_format'].upper()} to {settings['output_dir']}"
        )
    else:
        console.print(f"  [info]Input:    [/]File: {settings['input_file']}")
        if settings.get("output_file"):
            console.print(f"  [info]Output:  [/]{settings['output_file']}")
        else:
            console.print("  [info]Output:  [/]Auto-generated")
    console.print(f"  [info]Model:    [/]{settings['model_size']}")
    console.print(f"  [info]Device:   [/]{settings['device']}")
    console.print(f"  [info]Format:   [/]{settings['output_format']}")

    confirm = input("\nProceed? [Y/n]: ").strip().lower()
    if confirm == "n":
        console.print("[warning]Cancelled.[/]")
        sys.exit(0)

    return settings


def process_single_file(
    media_file: str,
    model_path: str,
    output_file: str,
    output_format: str,
    device: str,
    compute_type: str,
    beam_size: int,
    vad_filter: bool,
    print_live: bool,
    cleanup_temp: bool,
) -> Dict:
    """Process a single media file and return result."""
    try:
        transcribe_media(
            media_file=media_file,
            model_path=model_path,
            output_file=output_file,
            output_format=output_format,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=vad_filter,
            print_live=print_live,
            cleanup_temp=cleanup_temp,
        )
        return {"file": media_file, "status": "success", "output": output_file}
    except Exception as e:
        return {"file": media_file, "status": "failed", "error": str(e)}


def process_directory(
    input_dir: str,
    model_path: str,
    output_dir: str,
    output_format: str,
    device: str,
    compute_type: str,
    beam_size: int,
    vad_filter: bool,
    print_live: bool,
    cleanup_temp: bool,
) -> List[Dict]:
    """Process all media files in a directory."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all media files
    media_files = [
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_FORMATS
    ]

    if not media_files:
        console.print(f"[warning]No media files found in {input_dir}[/]")
        return []

    console.print(f"\n[info]Found {len(media_files)} media file(s) to process[/]")
    console.print(f"[info]Output directory: {output_dir}[/]\n")

    results = []
    for i, media_file in enumerate(media_files, 1):
        console.print(
            f"\n[info][{i}/{len(media_files)}] Processing:[/] {media_file.name}"
        )
        output_file = str(output_path / f"{media_file.stem}_transcript.{output_format}")

        result = process_single_file(
            media_file=str(media_file),
            model_path=model_path,
            output_file=output_file,
            output_format=output_format,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=vad_filter,
            print_live=print_live,
            cleanup_temp=cleanup_temp,
        )
        results.append(result)

    return results


def print_batch_summary(results: List[Dict]):
    """Print summary of batch processing results."""
    console.print("\n" + "=" * 50)
    console.print("[info]BATCH PROCESSING SUMMARY[/]")
    console.print("=" * 50)

    success = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "failed"]

    console.print(f"[info]Total:   [/]{len(results)}")
    console.print(f"[success]Success:[/] {len(success)}")
    console.print(f"[error]Failed:  [/]{len(failed)}")

    if failed:
        console.print("\n[error]Failed files:[/]")
        for r in failed:
            console.print(
                f"  - {Path(r['file']).name}: {r.get('error', 'Unknown error')}"
            )

    if success:
        console.print("\n[success]Success files:[/]")
        for r in success:
            console.print(f"  - {Path(r['file']).name} -> {r.get('output', 'N/A')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Transcribe audio or video files using Whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Transcribe a file:
    whisper2.py transcribe audio.mp3
    whisper2.py transcribe video.mp4 -f srt
  
  Batch process a directory:
    whisper2.py transcribe /path/to/videos -o /path/to/outputs -f json
  
  Interactive mode:
    whisper2.py transcribe --interactive
  
  Model management:
    whisper2.py models list
    whisper2.py models download medium
    whisper2.py models remove tiny
  
  Config management:
    whisper2.py config init
    whisper2.py config show
        """,
    )

    # Add subparsers
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Main transcribe command - allow running without subcommand
    transcribe_parser = subparsers.add_parser(
        "transcribe", help="Transcribe media file(s)"
    )
    transcribe_parser.add_argument(
        "input", nargs="?", help="Path to audio/video file or directory"
    )
    transcribe_parser.add_argument("-o", "--output", help="Output file or directory")
    transcribe_parser.add_argument("-m", "--model", help="Path to Whisper model")
    transcribe_parser.add_argument(
        "-d",
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="Device to run on",
    )
    transcribe_parser.add_argument(
        "-c",
        "--compute-type",
        default="int8",
        help="Compute type (int8, float16, float32)",
    )
    transcribe_parser.add_argument(
        "-b", "--beam-size", type=int, default=5, help="Beam size"
    )
    transcribe_parser.add_argument("--no-vad", action="store_true", help="Disable VAD")
    transcribe_parser.add_argument(
        "--print-live", action="store_true", help="Print live transcription"
    )
    transcribe_parser.add_argument(
        "--keep-temp", action="store_true", help="Keep temp audio files"
    )
    transcribe_parser.add_argument(
        "-f",
        "--format",
        dest="output_format",
        default="txt",
        choices=["txt", "srt", "vtt", "json", "csv"],
        help="Output format",
    )
    transcribe_parser.add_argument("--config", help="Config file path")
    transcribe_parser.add_argument(
        "--interactive", action="store_true", help="Interactive mode"
    )

    # Models subcommand
    models_parser = subparsers.add_parser("models", help="Model management")
    models_parser.add_argument(
        "action", choices=["list", "download", "remove"], help="Action to perform"
    )
    models_parser.add_argument(
        "size", nargs="?", help="Model size (tiny, base, small, medium, large)"
    )
    models_parser.add_argument("--model-dir", help="Model directory")
    models_parser.add_argument(
        "-d", "--device", default="cpu", help="Device for download"
    )

    # Config subcommand
    config_parser = subparsers.add_parser("config", help="Configuration management")
    config_parser.add_argument("action", choices=["show", "init", "set"], help="Action")
    config_parser.add_argument("key", nargs="?", help="Config key")
    config_parser.add_argument("value", nargs="?", help="Config value")

    args = parser.parse_args()

    # Handle empty command (default to transcribe)
    if args.command is None or args.command == "transcribe":
        # Load config if exists
        config = load_config(
            args.config if hasattr(args, "config") and args.config else None
        )

        # Interactive mode
        if hasattr(args, "interactive") and args.interactive:
            settings = get_interactive_settings()

            if settings.get("batch_mode"):
                results = process_directory(
                    input_dir=settings["input_dir"],
                    model_path=settings.get(
                        "model_path", config.get("model_path", get_default_model_path())
                    ),
                    output_dir=settings.get("output_dir", "./transcripts"),
                    output_format=settings.get("output_format", "txt"),
                    device=settings.get("device", config.get("device", "cpu")),
                    compute_type=config.get("compute_type", "int8"),
                    beam_size=config.get("beam_size", 5),
                    vad_filter=config.get("vad_filter", True),
                    print_live=False,
                    cleanup_temp=True,
                )
                print_batch_summary(results)
            else:
                process_single_file(
                    media_file=settings["input_file"],
                    model_path=settings.get(
                        "model_path", config.get("model_path", get_default_model_path())
                    ),
                    output_file=settings.get("output_file"),
                    output_format=settings.get("output_format", "txt"),
                    device=settings.get("device", config.get("device", "cpu")),
                    compute_type=config.get("compute_type", "int8"),
                    beam_size=config.get("beam_size", 5),
                    vad_filter=config.get("vad_filter", True),
                    print_live=True,
                    cleanup_temp=True,
                )
            sys.exit(0)

        # Non-interactive mode
        if args.command is None:
            # No subcommand given: prompt for input and use safe defaults
            input_path = input("Enter media file or directory: ").strip()
            device = "cpu"
            compute_type = "int8"
            beam_size = 5
            no_vad = False
            print_live = False
            keep_temp = False
            output_format = "txt"
            output = None
            model = None
        else:
            input_path = (
                args.input
                if args.input
                else input("Enter media file or directory: ").strip()
            )
            device = args.device
            compute_type = args.compute_type
            beam_size = args.beam_size
            no_vad = args.no_vad
            print_live = args.print_live
            keep_temp = args.keep_temp
            output_format = args.output_format
            output = args.output
            model = args.model

        # Determine if input is file or directory
        if Path(input_path).is_dir():
            # Batch mode
            output_dir = output or config.get("output_dir", "./transcripts")
            model_path = model or config.get(
                "model_path", get_default_model_path()
            )

            results = process_directory(
                input_dir=input_path,
                model_path=model_path,
                output_dir=output_dir,
                output_format=output_format,
                device=device,
                compute_type=compute_type,
                beam_size=beam_size,
                vad_filter=not no_vad,
                print_live=print_live,
                cleanup_temp=not keep_temp,
            )
            print_batch_summary(results)

        elif Path(input_path).exists():
            # Single file mode
            model_path = model or config.get(
                "model_path", get_default_model_path()
            )

            process_single_file(
                media_file=input_path,
                model_path=model_path,
                output_file=output,
                output_format=output_format,
                device=device,
                compute_type=compute_type,
                beam_size=beam_size,
                vad_filter=not no_vad,
                print_live=print_live,
                cleanup_temp=not keep_temp,
            )
        else:
            console.print(f"[error]Error: File or directory not found: {input_path}[/]")
            sys.exit(1)

    # Models command
    elif args.command == "models":
        if args.action == "list":
            models = list_models(args.model_dir)
            if models:
                console.print("[info]Available models:[/]")
                for m in models:
                    console.print(f"  - {m}")
            else:
                console.print(
                    "[warning]No models found. Run 'whisper2 models download <size>' to download one.[/]"
                )

        elif args.action == "download":
            if not args.size:
                console.print(
                    "[error]Error: Please specify model size (tiny, base, small, medium, large)[/]"
                )
                sys.exit(1)
            download_model(args.size, args.model_dir, args.device)

        elif args.action == "remove":
            if not args.size:
                console.print("[error]Error: Please specify model name[/]")
                sys.exit(1)
            remove_model(args.size, args.model_dir)

    # Config command
    elif args.command == "config":
        if args.action == "show":
            config = load_config()
            if config:
                console.print("[info]Current configuration:[/]")
                print(yaml.dump(config, default_flow_style=False))
            else:
                console.print(
                    "[warning]No configuration found. Run 'whisper2 config init' to create one.[/]"
                )

        elif args.action == "init":
            config = {
                "model_path": get_default_model_path("medium"),
                "device": "cpu",
                "output_format": "txt",
                "output_dir": "./transcripts",
                "compute_type": "int8",
                "beam_size": 5,
                "vad_filter": True,
            }
            save_config(config)

        elif args.action == "set":
            if not args.key or not args.value:
                console.print("[error]Error: Please specify key and value[/]")
                sys.exit(1)
            config = load_config()
            config[args.key] = args.value
            save_config(config)

    else:
        parser.print_help()
