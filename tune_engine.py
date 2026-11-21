"""
tune_engine.py - Synthesizer and melody generation engine for 25 Indian Classical Ragas.
Generates purely instrumental music using numpy and soundfile:
- Tuning: Base Sa = 220 Hz, just intonation ratios.
- Timbre: Pluck (sitar/veena) or Flute (with vibrato & breath noise).
- Drone: Tanpura loop (low Pa/Ma, Sa, Sa, low Sa every 2.4s).
- Melody rules: Raga note grammar (aaroh upward, avaroh downward), stepwise motion,
  vadi/samvadi weighting, phrase structure, emotion settings.
"""

import os
import json
import math
import random
import hashlib
import numpy as np
import soundfile as sf
from typing import Dict, List, Tuple, Any, Optional

SAMPLE_RATE = 44100
BASE_SA_FREQ = 220.0

BASE_RATIOS = {
    "Sa": 1.0,
    "re": 16.0 / 15.0,
    "Re": 9.0 / 8.0,
    "ga": 6.0 / 5.0,
    "Ga": 5.0 / 4.0,
    "Ma": 4.0 / 3.0,
    "Ma#": 45.0 / 32.0,
    "Pa": 3.0 / 2.0,
    "dha": 8.0 / 5.0,
    "Dha": 5.0 / 3.0,
    "ni": 9.0 / 5.0,
    "Ni": 15.0 / 8.0,
}

# Emotion configuration
# (bpm, note_lengths_beats, timbre, glide_chance, grace_chance, loudness, extra_dict)
EMOTION_CONFIGS = {
    "happy": {
        "bpm": 112,
        "note_lengths": [0.5, 1.0],
        "timbre": "pluck",
        "glide_chance": 0.1,
        "grace_chance": 0.15,
        "loudness": 0.8,
        "register": "middle_upper",
        "down_prob": 0.45,
    },
    "energetic": {
        "bpm": 138,
        "note_lengths": [0.25, 0.5],
        "timbre": "pluck",
        "glide_chance": 0.0,
        "grace_chance": 0.25,
        "loudness": 0.9,
        "register": "upper",
        "down_prob": 0.40,
    },
    "light": {
        "bpm": 104,
        "note_lengths": [0.5, 1.0],
        "timbre": "pluck",
        "glide_chance": 0.1,
        "grace_chance": 0.2,
        "loudness": 0.65,
        "register": "middle",
        "down_prob": 0.50,
    },
    "peaceful": {
        "bpm": 58,
        "note_lengths": [2.0, 3.0, 4.0],
        "timbre": "flute",
        "glide_chance": 0.5,
        "grace_chance": 0.0,
        "loudness": 0.45,
        "register": "all",
        "down_prob": 0.50,
        "drone_gain": 0.18,
    },
    "devotional": {
        "bpm": 66,
        "note_lengths": [1.0, 2.0, 3.0],
        "timbre": "flute",
        "glide_chance": 0.3,
        "grace_chance": 0.0,
        "loudness": 0.6,
        "register": "all",
        "down_prob": 0.50,
        "drone_gain": 0.16,
    },
    "romantic": {
        "bpm": 76,
        "note_lengths": [1.0, 2.0],
        "timbre": "flute",
        "glide_chance": 0.7,
        "grace_chance": 0.0,
        "loudness": 0.6,
        "register": "middle",
        "down_prob": 0.50,
    },
    "sad": {
        "bpm": 52,
        "note_lengths": [2.0, 3.0, 4.0],
        "timbre": "flute",
        "glide_chance": 0.6,
        "grace_chance": 0.0,
        "loudness": 0.4,
        "register": "lower_middle",
        "down_prob": 0.65,
    },
    "serious": {
        "bpm": 70,
        "note_lengths": [1.0, 2.0],
        "timbre": "pluck",
        "glide_chance": 0.2,
        "grace_chance": 0.0,
        "loudness": 0.7,
        "register": "lower",
        "down_prob": 0.55,
    },
}

_RAGA_NOTES_CACHE: Optional[Dict[str, Any]] = None

def load_raga_notes(path: str = "raga_notes.json") -> Dict[str, Any]:
    global _RAGA_NOTES_CACHE
    if _RAGA_NOTES_CACHE is not None:
        return _RAGA_NOTES_CACHE
    if not os.path.exists(path):
        alt_path = os.path.join(os.path.dirname(__file__), path)
        if os.path.exists(alt_path):
            path = alt_path
    with open(path, "r", encoding="utf-8") as f:
        _RAGA_NOTES_CACHE = json.load(f)
    return _RAGA_NOTES_CACHE

def get_base_swara(token: str) -> str:
    return token.lstrip(".").rstrip("'")

def swara_to_ratio(token: str) -> float:
    base = get_base_swara(token)
    ratio = BASE_RATIOS[base]
    if token.startswith("."):
        ratio *= 0.5
    if token.endswith("''"):
        ratio *= 4.0
    elif token.endswith("'"):
        ratio *= 2.0
    return ratio

def swara_to_freq(token: str) -> float:
    return BASE_SA_FREQ * swara_to_ratio(token)

def get_available_notes_for_raga(raga_info: Dict[str, Any]) -> List[str]:
    """
    Returns sorted list of available note tokens in ascending pitch
    across the range lower Pa (.Pa, ratio 0.75) to upper Pa (Pa', ratio 3.0).
    """
    aaroh = raga_info["aaroh"]
    avaroh = raga_info["avaroh"]
    raga_base_swaras = set(get_base_swara(t) for t in aaroh + avaroh)

    notes = []
    # Test lower, middle, upper octaves
    for swara in raga_base_swaras:
        # lower octave
        low_tok = f".{swara}"
        r_low = swara_to_ratio(low_tok)
        if 0.749 <= r_low <= 3.001:
            notes.append((r_low, low_tok))

        # middle octave
        mid_tok = swara
        r_mid = swara_to_ratio(mid_tok)
        if 0.749 <= r_mid <= 3.001:
            notes.append((r_mid, mid_tok))

        # upper octave
        up_tok = f"{swara}'"
        r_up = swara_to_ratio(up_tok)
        if 0.749 <= r_up <= 3.001:
            notes.append((r_up, up_tok))

    # Deduplicate and sort by ratio
    unique_map = {}
    for r, tok in notes:
        unique_map[tok] = r
    sorted_notes = sorted(unique_map.keys(), key=lambda t: unique_map[t])
    return sorted_notes

def generate_drone_track(raga_info: Dict[str, Any], total_seconds: float, gain: float = 0.08) -> np.ndarray:
    """
    Generates a tanpura loop under the whole tune:
    Plucks low Pa (or low Ma if raga has no Pa), Sa, Sa, low Sa every 2.4s.
    """
    aaroh_avaroh = raga_info["aaroh"] + raga_info["avaroh"]
    has_pa = any(get_base_swara(t) == "Pa" for t in aaroh_avaroh)
    first_ratio = (3.0 / 2.0) * 0.5 if has_pa else (4.0 / 3.0) * 0.5  # low Pa (0.75) or low Ma (0.6667)
    
    cycle_sec = 2.4
    cycle_samples = int(cycle_sec * SAMPLE_RATE)
    cycle = np.zeros(cycle_samples, dtype=np.float32)

    # 4 plucks at t = 0.0s, 0.6s, 1.2s, 1.8s
    plucks = [
        (0.0, first_ratio),  # low Pa or low Ma
        (0.6, 1.0),          # middle Sa
        (1.2, 1.0),          # middle Sa
        (1.8, 0.5),          # low Sa
    ]

    for start_t, ratio in plucks:
        f0 = BASE_SA_FREQ * ratio
        start_idx = int(start_t * SAMPLE_RATE)
        pluck_len = cycle_samples - start_idx
        t = np.arange(pluck_len, dtype=np.float32) / SAMPLE_RATE

        # Tanpura pluck timbre: harmonics 1 to 8, rich decay with gentle beating
        env = (1.0 - np.exp(-t / 0.015)) * np.exp(-t / 1.6)
        sig = np.zeros(pluck_len, dtype=np.float32)
        for h in range(1, 9):
            # Slight detuning on upper harmonics for shimmering tanpura jwari
            detune = 1.0 + 0.001 * (h % 3 - 1)
            amp = (1.0 / (h ** 0.85))
            sig += amp * np.sin(2.0 * np.pi * f0 * h * detune * t)
        
        cycle[start_idx:] += env * sig

    # Tile across total_seconds
    total_samples = int(total_seconds * SAMPLE_RATE)
    repeats = int(math.ceil(total_samples / cycle_samples))
    tiled = np.tile(cycle, repeats)[:total_samples]
    return tiled * gain

def synthesize_note(
    freq_curve: np.ndarray,
    timbre: str,
    start_phase: float,
    sample_rate: int = SAMPLE_RATE
) -> Tuple[np.ndarray, float]:
    """
    Synthesizes a single note with given instantaneous frequency curve.
    Returns (audio_samples, end_phase).
    """
    n_samples = len(freq_curve)
    if n_samples == 0:
        return np.array([], dtype=np.float32), start_phase

    # Continuous phase accumulation
    phase_inc = 2.0 * np.pi * freq_curve / sample_rate
    phase = start_phase + np.cumsum(phase_inc)
    end_phase = phase[-1] % (2.0 * np.pi)

    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    dur = n_samples / sample_rate

    if timbre == "pluck":
        # Harmonics 1 to 10 with base amplitude 1 / n^1.2
        # Fast attack (5 ms), exponential decay (~0.6 s), higher harmonics decay faster
        sig = np.zeros(n_samples, dtype=np.float32)
        att_samples = max(1, int(0.005 * sample_rate))
        attack_ramp = np.minimum(1.0, np.arange(n_samples, dtype=np.float32) / att_samples)

        for n in range(1, 11):
            tau_n = 0.6 / (n ** 0.4)
            decay_n = np.exp(-t / tau_n)
            amp_env = attack_ramp * decay_n * (1.0 / (n ** 1.2))
            sig += amp_env * np.sin(n * phase)
        return sig, end_phase

    else:
        # Flute timbre:
        # Harmonics 1 to 4 with amplitudes [1.0, 0.35, 0.15, 0.05]
        # Attack 80 ms, release 120 ms
        # Vibrato 5.2 Hz depth 0.4%
        # Very light filtered breath noise
        vib_phase = 2.0 * np.pi * 5.2 * t
        vib_factor = 1.0 + 0.004 * np.sin(vib_phase)
        vib_phase_acc = start_phase + np.cumsum(phase_inc * vib_factor)

        sig = np.zeros(n_samples, dtype=np.float32)
        flute_amps = [1.0, 0.35, 0.15, 0.05]
        for idx, amp in enumerate(flute_amps):
            h = idx + 1
            sig += amp * np.sin(h * vib_phase_acc)

        # Amplitude envelope
        att_time = min(0.08, dur * 0.3)
        rel_time = min(0.12, dur * 0.4)
        att_samples = max(1, int(att_time * sample_rate))
        rel_samples = max(1, int(rel_time * sample_rate))

        env = np.ones(n_samples, dtype=np.float32)
        if att_samples > 0:
            env[:att_samples] = np.linspace(0.0, 1.0, att_samples)
        if rel_samples > 0:
            env[-rel_samples:] *= np.linspace(1.0, 0.0, rel_samples)

        # Filtered breath noise
        raw_noise = np.random.RandomState(42).randn(n_samples).astype(np.float32)
        # 1-pole lowpass filter for soft breath
        breath = np.zeros(n_samples, dtype=np.float32)
        val = 0.0
        for i in range(n_samples):
            val = 0.15 * raw_noise[i] + 0.85 * val
            breath[i] = val
        
        flute_out = (sig + 0.02 * breath) * env
        return flute_out, end_phase

def generate_tune(raga: str, emotion: str, seed: Any = 0) -> Tuple[np.ndarray, int, List[str]]:
    """
    Generates an instrumental Indian Classical tune matching raga and emotion.
    Returns: (samples, sample_rate, swara_list)
    """
    notes_db = load_raga_notes()
    if raga not in notes_db:
        raise ValueError(f"Unknown raga: {raga}")

    raga_info = notes_db[raga]
    aaroh = raga_info["aaroh"]
    avaroh = raga_info["avaroh"]
    vadi = raga_info["vadi"]

    # Base swara sets
    aaroh_base = set(get_base_swara(t) for t in aaroh)
    avaroh_base = set(get_base_swara(t) for t in avaroh)
    raga_all_base = aaroh_base.union(avaroh_base)

    available_notes = get_available_notes_for_raga(raga_info)
    note_to_idx = {n: i for i, n in enumerate(available_notes)}

    cfg = EMOTION_CONFIGS.get(emotion, EMOTION_CONFIGS["peaceful"])
    bpm = cfg["bpm"]
    beat_sec = 60.0 / bpm
    timbre = cfg["timbre"]
    glide_chance = cfg["glide_chance"]
    grace_chance = cfg["grace_chance"]
    target_loudness = cfg["loudness"]
    down_prob = cfg.get("down_prob", 0.50)
    drone_gain = cfg.get("drone_gain", 0.08)

    # Initialize deterministic PRNG from seed
    # Use hashlib to obtain integer seed
    seed_int = int(hashlib.sha256(str(seed).encode("utf-8")).hexdigest()[:14], 16)
    rng = random.Random(seed_int)

    # TARGET DURATION: 31.5 seconds (within 30 to 34 s)
    TARGET_TOTAL_SEC = 31.5

    # Register biasing
    reg = cfg.get("register", "all")
    mid_sa_idx = note_to_idx.get("Sa", len(available_notes) // 2)

    # --- 1. COMPOSE PHRASES ---
    # Start on Sa, end on a long Sa.
    # Phrases of 4 to 9 notes, each ending on vadi, Sa or Pa, with short pause between phrases.
    # Shape: first 40% slow and free, then steady pulse, then settle to Sa.

    phrases = []  # List of phrases, each phrase is a list of note dicts
    current_swara = "Sa"
    elapsed_time = 0.0

    while elapsed_time < TARGET_TOTAL_SEC - 4.5:
        # Determine phrase length: 4 to 9 notes
        phrase_len = rng.randint(4, 9)
        phrase_notes = []
        is_first_40_pct = (elapsed_time / TARGET_TOTAL_SEC) < 0.40

        for n_idx in range(phrase_len):
            is_phrase_end = (n_idx == phrase_len - 1)
            curr_idx = note_to_idx[current_swara]

            if is_phrase_end:
                # Must end on vadi, Sa, or Pa
                # Find all valid endings from current_swara that satisfy the direction rule
                valid_endings = []
                for cand in available_notes:
                    cand_base = get_base_swara(cand)
                    cand_idx = note_to_idx[cand]
                    is_target_swara = (cand_base == vadi or cand_base == "Sa" or cand_base == "Pa")
                    if not is_target_swara:
                        continue

                    # Check transition legality
                    if cand_idx > curr_idx and cand_base in aaroh_base:
                        valid_endings.append(cand)
                    elif cand_idx < curr_idx and cand_base in avaroh_base:
                        valid_endings.append(cand)
                    elif cand_idx == curr_idx and cand_base in raga_all_base:
                        valid_endings.append(cand)

                if valid_endings:
                    # Weight endings: vadi gets higher weight
                    weights = []
                    for e in valid_endings:
                        eb = get_base_swara(e)
                        w = 4.0 if (emotion == "serious" and eb == vadi) else (2.5 if eb == vadi else 1.5)
                        # Distance penalty: closer notes preferred
                        dist = abs(note_to_idx[e] - curr_idx)
                        w = w / (1.0 + 0.3 * dist)
                        weights.append(w)
                    chosen_swara = rng.choices(valid_endings, weights=weights)[0]
                else:
                    chosen_swara = current_swara
            else:
                # Regular note in phrase
                # Decide direction
                cand_up = [n for n in available_notes if note_to_idx[n] > curr_idx and get_base_swara(n) in aaroh_base]
                cand_down = [n for n in available_notes if note_to_idx[n] < curr_idx and get_base_swara(n) in avaroh_base]

                # Boundary & register bias
                go_down = rng.random() < down_prob
                if not cand_down:
                    go_down = False
                elif not cand_up:
                    go_down = True
                elif reg == "upper" and curr_idx < mid_sa_idx:
                    go_down = False
                elif reg == "lower" and curr_idx > mid_sa_idx + 2:
                    go_down = True

                cands = cand_down if go_down else cand_up
                if not cands:
                    cands = cand_up if go_down else cand_down

                if cands:
                    # Mostly stepwise: 1 note 70%, 2 notes 20%, 3 notes 10%
                    step_size = rng.choices([1, 2, 3], weights=[0.70, 0.20, 0.10])[0]
                    if go_down:
                        # Order from closest (largest index) downwards
                        cands_sorted = sorted(cands, key=lambda n: note_to_idx[n], reverse=True)
                    else:
                        # Order from closest (smallest index) upwards
                        cands_sorted = sorted(cands, key=lambda n: note_to_idx[n])

                    chosen_idx = min(step_size - 1, len(cands_sorted) - 1)
                    chosen_swara = cands_sorted[chosen_idx]
                else:
                    chosen_swara = current_swara

            # Beat duration for this note
            base_beats = rng.choice(cfg["note_lengths"])
            if is_first_40_pct:
                # Alap style: slower and freer note lengths
                note_dur = base_beats * beat_sec * rng.uniform(1.2, 1.8)
            else:
                note_dur = base_beats * beat_sec

            phrase_notes.append({
                "swara": chosen_swara,
                "duration": note_dur,
            })
            current_swara = chosen_swara
            elapsed_time += note_dur

        # Pause between phrases
        pause_dur = (beat_sec * 0.8) if emotion == "peaceful" else (beat_sec * 0.4)
        phrases.append({
            "notes": phrase_notes,
            "pause": pause_dur
        })
        elapsed_time += pause_dur

    # --- 2. FINAL SETTLING PHRASE (ENDING ON LONG Sa) ---
    # Settle down to Sa
    final_notes = []
    target_final = "Sa"
    curr_idx = note_to_idx[current_swara]
    final_sa_idx = note_to_idx["Sa"]

    # If not on Sa, step towards Sa
    steps_left = 3
    while current_swara != "Sa" and steps_left > 0:
        steps_left -= 1
        curr_idx = note_to_idx[current_swara]
        if curr_idx > final_sa_idx:
            cands = [n for n in available_notes if note_to_idx[n] < curr_idx and get_base_swara(n) in avaroh_base]
            if cands:
                # pick closest moving towards Sa
                cands_sorted = sorted(cands, key=lambda n: abs(note_to_idx[n] - final_sa_idx))
                next_swara = cands_sorted[0]
            else:
                next_swara = "Sa"
        else:
            cands = [n for n in available_notes if note_to_idx[n] > curr_idx and get_base_swara(n) in aaroh_base]
            if cands:
                cands_sorted = sorted(cands, key=lambda n: abs(note_to_idx[n] - final_sa_idx))
                next_swara = cands_sorted[0]
            else:
                next_swara = "Sa"

        final_notes.append({
            "swara": next_swara,
            "duration": beat_sec * 1.0
        })
        current_swara = next_swara

    # Ensure last note is explicitly Sa and long enough to reach ~32 seconds
    remaining_sec = max(2.5, TARGET_TOTAL_SEC - elapsed_time)
    final_notes.append({
        "swara": "Sa",
        "duration": remaining_sec
    })
    phrases.append({
        "notes": final_notes,
        "pause": 0.0
    })

    # --- 3. EXTRACT SWARA LIST & APPLY ORNAMENTS (GLIDES & GRACES) ---
    flat_notes = []
    for p in phrases:
        for idx, n in enumerate(p["notes"]):
            flat_notes.append(n)
        if p["pause"] > 0:
            flat_notes.append({"swara": "REST", "duration": p["pause"]})

    # Ensure first swara is Sa and last swara is Sa
    # Build swara_list containing only real swara tokens (no REST)
    swara_list = [n["swara"] for n in flat_notes if n["swara"] != "REST"]
    if swara_list[0] != "Sa":
        swara_list.insert(0, "Sa")
        flat_notes.insert(0, {"swara": "Sa", "duration": beat_sec * 1.5})
    if swara_list[-1] != "Sa":
        swara_list.append("Sa")

    # Render audio note by note with phase continuation
    rendered_blocks = []
    current_phase = 0.0

    for i, item in enumerate(flat_notes):
        tok = item["swara"]
        dur = item["duration"]
        n_samples = max(1, int(dur * SAMPLE_RATE))

        if tok == "REST":
            # Silence block
            rendered_blocks.append(np.zeros(n_samples, dtype=np.float32))
            continue

        f_curr = swara_to_freq(tok)

        # Check for grace note: quick extra note (45 ms) just before main note
        has_grace = (rng.random() < grace_chance and dur > 0.35 and i > 0)
        if has_grace:
            # Pick a neighbouring step
            curr_i = note_to_idx[tok]
            grace_cand = available_notes[max(0, curr_i - 1)] if curr_i > 0 else available_notes[min(len(available_notes) - 1, curr_i + 1)]
            f_grace = swara_to_freq(grace_cand)
            grace_dur = 0.045
            grace_samples = int(grace_dur * SAMPLE_RATE)
            grace_freqs = np.full(grace_samples, f_grace, dtype=np.float32)
            grace_audio, current_phase = synthesize_note(grace_freqs, timbre, current_phase)
            rendered_blocks.append(grace_audio)
            # Subtract grace duration from main note
            n_samples = max(1, n_samples - grace_samples)

        # Check for glide into next note: slides in last quarter
        next_tok = None
        for j in range(i + 1, len(flat_notes)):
            if flat_notes[j]["swara"] != "REST":
                next_tok = flat_notes[j]["swara"]
                break

        has_glide = (rng.random() < glide_chance and next_tok is not None and next_tok != tok and dur > 0.4)
        freq_curve = np.full(n_samples, f_curr, dtype=np.float32)

        if has_glide:
            f_next = swara_to_freq(next_tok)
            glide_len = int(n_samples * 0.25)
            if glide_len > 10:
                t_interp = np.linspace(0.0, 1.0, glide_len)
                # Smooth cosine transition
                smooth = 0.5 * (1.0 - np.cos(np.pi * t_interp))
                freq_curve[-glide_len:] = f_curr + (f_next - f_curr) * smooth

        note_audio, current_phase = synthesize_note(freq_curve, timbre, current_phase)
        rendered_blocks.append(note_audio)

    # Concatenate all rendered melody blocks
    melody = np.concatenate(rendered_blocks)
    total_samples = len(melody)
    total_sec = total_samples / SAMPLE_RATE

    # Clamp total length between 30.0 and 34.0 seconds
    if total_sec > 33.5:
        max_samples = int(33.5 * SAMPLE_RATE)
        melody = melody[:max_samples]
        total_samples = max_samples
        total_sec = 33.5
    elif total_sec < 30.5:
        pad_len = int((31.5 - total_sec) * SAMPLE_RATE)
        melody = np.pad(melody, (0, pad_len))
        total_samples = len(melody)
        total_sec = total_samples / SAMPLE_RATE

    # Add Tanpura drone
    drone = generate_drone_track(raga_info, total_sec, gain=drone_gain)
    if len(drone) < total_samples:
        drone = np.pad(drone, (0, total_samples - len(drone)))
    else:
        drone = drone[:total_samples]

    combined = (melody * target_loudness) + drone

    # Apply 2.0s fade out at the very end
    fade_samples = int(2.0 * SAMPLE_RATE)
    if total_samples > fade_samples:
        fade_curve = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        combined[-fade_samples:] *= fade_curve

    # Normalize to peak -3 dBFS (0.7079)
    peak = np.max(np.abs(combined))
    if peak > 1e-5:
        target_peak = 10.0 ** (-3.0 / 20.0)  # ~0.707945
        combined = (combined / peak) * target_peak

    return combined.astype(np.float32), SAMPLE_RATE, swara_list

def get_or_generate_tune_clip(
    raga: str,
    emotion: str,
    seed: Any,
    cache_dir: str = "generated_cache"
) -> Dict[str, Any]:
    """
    Checks cache for hash(raga, emotion, seed). If not found, generates tune,
    saves 16-bit PCM WAV into cache_dir, and returns metadata dict.
    """
    os.makedirs(cache_dir, exist_ok=True)
    hash_key = hashlib.sha256(f"{raga}_{emotion}_{seed}".encode("utf-8")).hexdigest()[:16]
    wav_filename = f"{hash_key}.wav"
    wav_path = os.path.join(cache_dir, wav_filename)

    if os.path.exists(wav_path):
        data, sr = sf.read(wav_path)
        dur = round(len(data) / sr, 2)
        energy = round(float(np.sqrt(np.mean(data ** 2))), 4)
        bpm = EMOTION_CONFIGS.get(emotion, {}).get("bpm", 100)
        return {
            "clip_file": wav_path.replace("\\", "/"),
            "audio_url": f"/generated/{wav_filename}",
            "raga": raga,
            "target_emotion": emotion,
            "duration": dur,
            "tempo": bpm,
            "energy": energy,
            "is_generated": True,
        }

    # Generate new tune
    samples, sr, swara_list = generate_tune(raga, emotion, seed)
    sf.write(wav_path, samples, sr, subtype="PCM_16")

    dur = round(len(samples) / sr, 2)
    energy = round(float(np.sqrt(np.mean(samples ** 2))), 4)
    bpm = EMOTION_CONFIGS.get(emotion, {}).get("bpm", 100)

    return {
        "clip_file": wav_path.replace("\\", "/"),
        "audio_url": f"/generated/{wav_filename}",
        "raga": raga,
        "target_emotion": emotion,
        "duration": dur,
        "tempo": bpm,
        "energy": energy,
        "is_generated": True,
        "swara_list": swara_list,
    }
