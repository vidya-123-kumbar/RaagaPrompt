"""
build_dataset_index.py - Dataset indexing, trimming, feature extraction, and grouping.
"""

import os
import sys
import glob
import shutil
import subprocess
import argparse
import csv
import numpy as np
import soundfile as sf

AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac', '.wma'}

RAGA_FOLDER_PATTERNS = [
    ("bhairav", "bhairav"),
    ("bhoop", "bhupali"),
    ("bhupali", "bhupali"),
    ("madhuvanti", "madhuvanti"),
    ("shudh sarang", "shudh_sarang"),
    ("shuddh sarang", "shudh_sarang"),
    ("yaman", "yaman"),
]

def find_archive_path(explicit_path=None):
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    if os.environ.get("DATASET_DIR"):
        candidates.append(os.environ["DATASET_DIR"])
    candidates.extend([
        r"C:\Users\cheta\Downloads\archive",
        r"C:\Users\Siddu Kumbar\Downloads\archive",
    ])
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError(f"Archive directory not found in candidates: {candidates}")

def detect_raga_from_path(file_path):
    lower_path = file_path.lower().replace("\\", "/")
    # Ensure bhairavi is not accidentally classified as bhairav
    if "bhairavi" in lower_path:
        return None
    for pattern, raga_id in RAGA_FOLDER_PATTERNS:
        if pattern in lower_path:
            return raga_id
    return None

def check_ffmpeg_available():
    return shutil.which("ffmpeg") is not None

def decode_audio(file_path, use_ffmpeg=False):
    """
    Decodes audio file. If use_ffmpeg is True and ffmpeg is found, uses ffmpeg
    pipe to WAV; otherwise decodes with soundfile (libsndfile).
    """
    if use_ffmpeg and check_ffmpeg_available():
        try:
            cmd = [
                "ffmpeg", "-i", file_path,
                "-f", "wav", "-vn",
                "pipe:1"
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, _ = proc.communicate()
            if proc.returncode == 0:
                import io
                data, sr = sf.read(io.BytesIO(stdout), dtype="float32")
                return data, sr, "ffmpeg"
        except Exception:
            pass
    # Fallback to soundfile native reading
    data, sr = sf.read(file_path, dtype="float32")
    return data, sr, "soundfile"

def estimate_tempo_numpy(y, sr, min_bpm=40, max_bpm=180):
    """
    Estimate tempo using onset-envelope autocorrelation (numpy only), bounded between 40 and 180 BPM.
    """
    if y.ndim > 1:
        y_mono = np.mean(y, axis=1)
    else:
        y_mono = y

    n_fft = 2048
    hop = 512
    n_frames = (len(y_mono) - n_fft) // hop
    if n_frames <= 1:
        return 100.0

    # Frame slicing with strides
    shape = (n_frames, n_fft)
    strides = (y_mono.strides[0] * hop, y_mono.strides[0])
    frames = np.lib.stride_tricks.as_strided(y_mono, shape=shape, strides=strides)

    window = np.hanning(n_fft)
    windowed = frames * window
    spec = np.abs(np.fft.rfft(windowed, axis=1))

    # Spectral flux onset envelope
    flux = np.diff(spec, axis=0)
    flux = np.maximum(0, flux)
    onset_env = np.sum(flux, axis=1)

    # Standardize onset envelope
    onset_env = onset_env - np.mean(onset_env)
    std = np.std(onset_env)
    if std > 1e-6:
        onset_env = onset_env / std

    # Autocorrelation of onset envelope
    corr = np.correlate(onset_env, onset_env, mode='full')
    corr = corr[len(corr) // 2:]

    fps = sr / hop
    min_lag = int(round(fps * 60.0 / max_bpm))
    max_lag = int(round(fps * 60.0 / min_bpm))

    if max_lag >= len(corr):
        max_lag = len(corr) - 1
    if min_lag >= max_lag:
        return 100.0

    peak_lag = min_lag + np.argmax(corr[min_lag:max_lag + 1])
    tempo = 60.0 * fps / peak_lag
    return round(float(tempo), 1)

def compute_rms_energy(y):
    """Compute RMS energy."""
    return round(float(np.sqrt(np.mean(y ** 2))), 4)

def apply_fade(audio, sr, fade_duration=1.0):
    """Apply linear fade in and fade out."""
    audio_out = audio.copy()
    fade_samples = min(int(fade_duration * sr), len(audio_out) // 2)
    if fade_samples <= 0:
        return audio_out

    if audio_out.ndim > 1:
        fade_in = np.linspace(0.0, 1.0, fade_samples)[:, None]
        fade_out = np.linspace(1.0, 0.0, fade_samples)[:, None]
    else:
        fade_in = np.linspace(0.0, 1.0, fade_samples)
        fade_out = np.linspace(1.0, 0.0, fade_samples)

    audio_out[:fade_samples] *= fade_in
    audio_out[-fade_samples:] *= fade_out
    return audio_out

def trim_and_fade(audio, sr, skip_pct=0.10, target_duration=45.0, fade_sec=1.0):
    """
    Skip the first 10%, extract 30-45 seconds (or remainder if shorter), and apply 1s fade in/out.
    """
    total_samples = len(audio)
    start_sample = int(total_samples * skip_pct)
    max_clip_samples = int(target_duration * sr)
    end_sample = min(total_samples, start_sample + max_clip_samples)
    
    clip = audio[start_sample:end_sample]
    faded_clip = apply_fade(clip, sr, fade_sec)
    clip_dur = round(len(faded_clip) / sr, 2)
    return faded_clip, clip_dur

def load_emotion_overrides(overrides_path="emotion_overrides.csv"):
    overrides = {}
    if os.path.exists(overrides_path):
        with open(overrides_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                clip = row.get("clip_file", "").strip()
                group = row.get("group", "").strip()
                if clip and group:
                    overrides[clip] = group
                    overrides[os.path.basename(clip)] = group
    return overrides

def build_index(archive_path=None, output_dir="dataset_clips", index_csv="dataset_index.csv"):
    archive_dir = find_archive_path(archive_path)
    print(f"=== Dataset Source Directory: {archive_dir} ===")

    has_ffmpeg = check_ffmpeg_available()
    decoder_used = "ffmpeg" if has_ffmpeg else "soundfile (libsndfile)"
    print(f"Decoder available: {decoder_used}")
    print("Tempo estimation: numpy-only onset-envelope autocorrelation (40-180 BPM range)")

    # 1. Discover files
    all_files = glob.glob(os.path.join(archive_dir, "**", "*"), recursive=True)
    all_files = [f for f in all_files if os.path.isfile(f)]
    audio_files = [f for f in all_files if os.path.splitext(f)[1].lower() in AUDIO_EXTENSIONS]
    skipped_files = [f for f in all_files if f not in audio_files]

    print(f"\n[Inspection Summary]")
    print(f"Total files scanned: {len(all_files)}")
    print(f"Audio files detected: {len(audio_files)}")
    print(f"Skipped non-audio files: {len(skipped_files)}")

    # Group files by raga
    raga_files = {}
    raga_metadata = {}
    for f in audio_files:
        raga = detect_raga_from_path(f)
        if not raga:
            continue
        if raga not in raga_files:
            raga_files[raga] = []
        raga_files[raga].append(f)

    # Inspect durations & sample rates
    print(f"\n--- Raga Audio Files Inspection ---")
    for raga, flist in sorted(raga_files.items()):
        durations = []
        sample_rates = set()
        for f in flist:
            info = sf.info(f)
            durations.append(info.duration)
            sample_rates.add(info.samplerate)
        print(f"Raga: {raga:<13} | Count: {len(flist):2d} | Durations: {min(durations):5.2f}s - {max(durations):5.2f}s | Sample Rates: {list(sample_rates)}")

    # 2. Process clips and extract features
    os.makedirs(output_dir, exist_ok=True)
    processed_records = []

    print("\nProcessing audio clips (trimming 10%, up to 45s, 1s fade, tempo & energy)...")
    for raga, flist in sorted(raga_files.items()):
        raga_clip_dir = os.path.join(output_dir, raga)
        os.makedirs(raga_clip_dir, exist_ok=True)

        for src_file in sorted(flist):
            data, sr, dec = decode_audio(src_file, use_ffmpeg=has_ffmpeg)
            orig_duration = round(len(data) / sr, 2)

            trimmed_audio, clip_duration = trim_and_fade(data, sr, skip_pct=0.10, target_duration=45.0, fade_sec=1.0)
            tempo = estimate_tempo_numpy(trimmed_audio, sr, min_bpm=40, max_bpm=180)
            energy = compute_rms_energy(trimmed_audio)

            # Output filename
            base_name = os.path.splitext(os.path.basename(src_file))[0] + ".wav"
            out_clip_path = os.path.join(raga_clip_dir, base_name)
            sf.write(out_clip_path, trimmed_audio, sr)

            rel_clip_path = os.path.join(output_dir, raga, base_name).replace("\\", "/")
            processed_records.append({
                "clip_file": rel_clip_path,
                "raga": raga,
                "duration": clip_duration,
                "tempo": tempo,
                "energy": energy,
                "group": "all",  # will be assigned below
                "source_file": src_file
            })

    # 3. Grouping logic
    # - Bhupali: split into "happy" (higher tempo+energy) and "peaceful" (lower tempo+energy)
    # - Bhairav: split into "serious" (higher tempo+energy) and "peaceful_devotional" (lower tempo+energy)
    # - Madhuvanti, Yaman, Shudh Sarang: "all"
    overrides = load_emotion_overrides("emotion_overrides.csv")

    for raga in sorted(raga_files.keys()):
        raga_records = [r for r in processed_records if r["raga"] == raga]
        if raga in ("bhupali", "bhairav"):
            tempos = np.array([r["tempo"] for r in raga_records])
            energies = np.array([r["energy"] for r in raga_records])

            t_std = np.std(tempos) if np.std(tempos) > 1e-6 else 1.0
            e_std = np.std(energies) if np.std(energies) > 1e-6 else 1.0

            t_norm = (tempos - np.mean(tempos)) / t_std
            e_norm = (energies - np.mean(energies)) / e_std
            scores = t_norm + e_norm

            for r, score in zip(raga_records, scores):
                r["_score"] = score

            # Sort by score for clean median division
            raga_records.sort(key=lambda x: x["_score"])
            split_idx = len(raga_records) // 2

            for i, r in enumerate(raga_records):
                if raga == "bhupali":
                    assigned_group = "peaceful" if i < split_idx else "happy"
                elif raga == "bhairav":
                    assigned_group = "peaceful_devotional" if i < split_idx else "serious"
                r["group"] = assigned_group

        else:
            for r in raga_records:
                r["group"] = "all"

    # Apply manual overrides if present
    for r in processed_records:
        clip_name = r["clip_file"]
        base_name = os.path.basename(clip_name)
        if clip_name in overrides:
            r["group"] = overrides[clip_name]
        elif base_name in overrides:
            r["group"] = overrides[base_name]

    # Clean temporary _score field
    for r in processed_records:
        r.pop("_score", None)

    # 4. Write dataset_index.csv
    fieldnames = ["clip_file", "raga", "duration", "tempo", "energy", "group", "source_file"]
    with open(index_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in processed_records:
            writer.writerow(r)

    print(f"\n[Dataset Index Written]: {index_csv} with {len(processed_records)} records.")

    # 5. Print table of clips per raga and per group
    print_summary_table(processed_records)
    return processed_records

def print_summary_table(records):
    from collections import defaultdict
    summary = defaultdict(lambda: defaultdict(int))
    for r in records:
        summary[r["raga"]][r["group"]] += 1

    print("\n" + "="*58)
    print(f"{'Raga':<16} | {'Group':<22} | {'Clips Count':<10}")
    print("-" * 58)
    total_clips = 0
    for raga in sorted(summary.keys()):
        for group in sorted(summary[raga].keys()):
            cnt = summary[raga][group]
            total_clips += cnt
            print(f"{raga:<16} | {group:<22} | {cnt:<10}")
    print("-" * 58)
    print(f"{'TOTAL':<16} | {'ALL GROUPS':<22} | {total_clips:<10}")
    print("="*58 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build dataset clips and index")
    parser.add_argument("--archive-dir", help="Path to archive dataset")
    parser.add_argument("--output-dir", default="dataset_clips", help="Output directory for clips")
    parser.add_argument("--index-csv", default="dataset_index.csv", help="Output index CSV path")
    args = parser.parse_args()

    build_index(args.archive_dir, args.output_dir, args.index_csv)
