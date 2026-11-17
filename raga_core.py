"""
raga_core.py - Exact-match retrieval and parsing for 5 Indian Classical Ragas.
Plays a clip ONLY when the detected raga supports the target emotion exactly.
No substitution, no closest-match, no notes.
"""

import os
import re
import csv
import hashlib
from typing import Dict, List, Optional, Tuple, Any

SUPPORTED_RAGAS = {
    "yaman": ["peaceful", "romantic", "devotional"],
    "bhupali": ["happy", "peaceful"],
    "bhairav": ["devotional", "serious", "peaceful"],
    "madhuvanti": ["romantic", "sad"],
    "shudh_sarang": ["happy", "light", "energetic"],
}

RAGA_DISPLAY_NAMES = {
    "yaman": "Yaman",
    "bhupali": "Bhupali",
    "bhairav": "Bhairav",
    "madhuvanti": "Madhuvanti",
    "shudh_sarang": "Shudh Sarang",
}

ALL_CANONICAL_EMOTIONS = [
    "peaceful", "romantic", "devotional", "happy", "serious", "sad", "light", "energetic"
]

HIGH_ENERGY_EMOTIONS = {"happy", "energetic", "light"}
CALM_EMOTIONS = {"peaceful", "sad", "devotional", "romantic"}

UNSUPPORTED_RAGA_NAMES = [
    "bhairavi", "hamsadhwani", "shivaranjini", "shivaranjani", "malkauns",
    "darbari", "darbari kanada", "todi", "kafi", "bageshri", "bilawal",
    "desh", "tilak kamod", "marwa", "purvi", "asavari", "khamaj",
    "kedar", "bihag", "bhimpalasi", "jog", "charukeshi", "ahiri",
    "kalavati", "shankara", "chayanat", "jaunpuri", "pilu", "maru bihag", "shree"
]

RAGA_SYNONYMS = {
    "bhupali": ["bhupali", "bhoopali", "bhoop", "bhup", "bhopali"],
    "bhairav": ["bhairav", "bhairava"],
    "madhuvanti": ["madhuvanti", "madhuwanti", "madhuvamti"],
    "shudh_sarang": ["shudh_sarang", "shudh sarang", "shuddh sarang", "shuddha sarang", "shudhsarang", "shuddhasarang"],
    "yaman": ["yaman", "aimen", "iman", "kalyan"],
}

TARGET_EMOTION_KEYWORDS = {
    "peaceful": [
        "peaceful", "peace", "calm", "calming", "calmness", "relaxed", "relax", "relaxing",
        "relaxation", "serene", "serenity", "tranquil", "tranquility", "soothing", "soothe",
        "meditative", "meditation", "unwind", "chill", "quiet", "stillness"
    ],
    "romantic": [
        "romantic", "romance", "love", "loving", "affection", "affectionate", "passion",
        "passionate", "intimate", "intimacy"
    ],
    "devotional": [
        "devotional", "devotion", "bhakti", "spiritual", "spirituality", "sacred", "prayer",
        "praying", "divine", "worship", "pious", "piety", "god"
    ],
    "happy": [
        "happy", "happiness", "joy", "joyful", "cheer", "cheerful", "uplift", "uplifting",
        "delighted", "delight", "glad", "bliss", "blissful", "euphoric", "euphoria"
    ],
    "serious": [
        "serious", "gravity", "grave", "solemn", "solemnity", "contemplative", "contemplation",
        "somber", "sombre", "intense", "depth", "reflective"
    ],
    "sad": [
        "sad", "sadness", "longing", "sorrow", "sorrowful", "grief", "melancholy", "melancholic",
        "heartbroken", "crying", "cry", "tearful", "weeping", "mourning"
    ],
    "light": [
        "light", "lighthearted", "playful", "playfulness", "carefree", "airy", "breezy", "whimsical"
    ],
    "energetic": [
        "energetic", "energy", "active", "dynamic", "vibrant", "lively", "vigor", "vigorous",
        "enthusiastic", "excited", "exciting", "pumped"
    ]
}

START_EMOTIONS = [
    "stressed", "stress", "angry", "anger", "tired", "fatigue", "fatigued",
    "lonely", "loneliness", "anxious", "anxiety", "restless", "restlessness",
    "depressed", "depression", "exhausted", "exhaustion", "frustrated", "frustration",
    "tense", "tension", "bored", "boredom", "nervous", "nervousness",
    "overwhelmed", "agitated", "agitation", "irritated", "irritation",
    "drained", "confused", "fearful", "fear", "worried", "worry",
    "burnout", "uneasy", "gloomy", "upset", "distressed", "panicked", "panic",
    "heartbroken", "grief", "sad", "sadness", "longing"
]

def load_dataset_index(csv_path="dataset_index.csv", overrides_csv="emotion_overrides.csv") -> List[Dict[str, Any]]:
    records = []
    if not os.path.exists(csv_path):
        return records
    overrides = {}
    if os.path.exists(overrides_csv):
        with open(overrides_csv, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                c = row.get("clip_file", "").strip()
                g = row.get("group", "").strip()
                if c and g:
                    overrides[c] = g
                    overrides[os.path.basename(c)] = g

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clip_path = row["clip_file"].replace("\\", "/")
            base_name = os.path.basename(clip_path)
            group = overrides.get(clip_path, overrides.get(base_name, row.get("group", "all")))
            records.append({
                "clip_file": clip_path,
                "raga": row["raga"],
                "duration": float(row["duration"]),
                "tempo": float(row["tempo"]),
                "energy": float(row["energy"]),
                "group": group,
                "source_file": row["source_file"],
            })
    return records

def detect_raga_in_text(text: str) -> Tuple[Optional[str], bool, Optional[str]]:
    """
    Returns (detected_raga_or_name, is_supported, matched_raw_name).
    Checks unsupported names first (e.g. bhairavi, hamsadhwani) so 'Bhairavi' never matches 'bhairav'.
    Matches even without spaces (e.g., 'ragaYaman', 'usingBhoop').
    """
    lower = text.lower()

    # 1. Check unsupported ragas FIRST
    for unsupp in UNSUPPORTED_RAGA_NAMES:
        pattern = re.escape(unsupp)
        if re.search(pattern, lower):
            return unsupp, False, unsupp

    # 2. Check supported ragas and their aliases
    for raga_id, aliases in [
        ("shudh_sarang", RAGA_SYNONYMS["shudh_sarang"]),
        ("bhupali", RAGA_SYNONYMS["bhupali"]),
        ("bhairav", RAGA_SYNONYMS["bhairav"]),
        ("madhuvanti", RAGA_SYNONYMS["madhuvanti"]),
        ("yaman", RAGA_SYNONYMS["yaman"]),
    ]:
        for alias in aliases:
            pattern = re.escape(alias).replace(r"\ ", r"\s*").replace("_", r"[\s_]*")
            match = re.search(pattern, lower)
            if match:
                # If matched bhairav, make double sure it's not bhairavi
                if raga_id == "bhairav":
                    start_pos = match.start()
                    sub_after = lower[start_pos:]
                    if sub_after.startswith("bhairavi"):
                        return "bhairavi", False, "bhairavi"
                return raga_id, True, match.group(0)

    return None, True, None

def detect_start_emotion_with_span(text: str) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    """Detects starting emotion from text vocabulary, prioritizing phrases after 'I am', 'feeling', etc."""
    lower = text.lower()

    marker_patterns = [
        r"(?:i\s+am|i'm|im|feeling|feel|felt|been|started\s+as)\s+([a-z]+)",
        r"(?:from|started\s+with)\s+([a-z]+)",
    ]
    for mp in marker_patterns:
        m = re.search(mp, lower)
        if m:
            cand = m.group(1)
            for sem in START_EMOTIONS:
                if cand == sem:
                    return normalize_start_emotion(sem), m.span(1)

    for sem in START_EMOTIONS:
        m = re.search(r"\b" + re.escape(sem) + r"\b", lower)
        if m:
            return normalize_start_emotion(sem), m.span()

    return None, None

def normalize_start_emotion(sem: str) -> str:
    if sem in ("stress", "stressed"):
        return "stressed"
    if sem in ("anger", "angry"):
        return "angry"
    if sem in ("tired", "fatigue", "fatigued"):
        return "tired"
    if sem in ("lonely", "loneliness"):
        return "lonely"
    if sem in ("anxious", "anxiety"):
        return "anxious"
    if sem in ("restless", "restlessness"):
        return "restless"
    if sem in ("depressed", "depression"):
        return "depressed"
    if sem in ("exhausted", "exhaustion"):
        return "exhausted"
    if sem in ("frustrated", "frustration"):
        return "frustrated"
    if sem in ("tense", "tension"):
        return "tense"
    if sem in ("bored", "boredom"):
        return "bored"
    if sem in ("nervous", "nervousness"):
        return "nervous"
    if sem in ("grief", "heartbroken", "sad", "sadness"):
        return "sad"
    if sem == "longing":
        return "longing"
    return sem

def detect_target_emotion(text: str, exclude_span: Optional[Tuple[int, int]] = None) -> Optional[str]:
    """
    Detects target emotion from text without substitution. Maps to one of:
    peaceful, romantic, devotional, happy, serious, sad, light, energetic.
    Treats 'calm' as 'peaceful' and 'longing' as 'sad'.
    """
    lower = text.lower()

    # Look for goal markers first (e.g., "to feel calm", "make me happy", "for romance", "happy mood")
    goal_patterns = [
        r"(?:to\s+feel|to\s+be|become|make\s+me|for|want|need|seek|seeking|bring|reach|desire|express\s+my)\s+([a-z]+)",
        r"(?:mood|vibe|state|atmosphere)\s*(?:of|is|:)?\s*([a-z]+)",
        r"([a-z]+)\s+(?:mood|vibe|state|feeling|atmosphere)",
        r"(?:play|hear)\s+(?:something\s+)?([a-z]+)",
    ]

    for gp in goal_patterns:
        for m in re.finditer(gp, lower):
            cand = m.group(1)
            for canon, kws in TARGET_EMOTION_KEYWORDS.items():
                if cand in kws:
                    return canon

    # Scan for all keyword matches
    matches = []
    for canon, kws in TARGET_EMOTION_KEYWORDS.items():
        for kw in kws:
            for m in re.finditer(r"\b" + re.escape(kw) + r"\b", lower):
                if exclude_span and (m.start() >= exclude_span[0] and m.end() <= exclude_span[1]):
                    continue
                matches.append((m.start(), canon, kw))

    if matches:
        matches.sort(key=lambda x: x[0], reverse=True)
        return matches[0][1]

    return None

def parse_prompt(prompt: str) -> Dict[str, Any]:
    """
    Parses a user prompt:
    Detects raga (or unsupported raga), start emotion, and target emotion.
    Exact-match: never substitutes target emotion based on raga.
    """
    raga, is_supported, raw_raga = detect_raga_in_text(prompt)
    start_emotion, start_span = detect_start_emotion_with_span(prompt)
    target_emotion = detect_target_emotion(prompt, exclude_span=start_span)

    # If start emotion was detected but no separate target emotion,
    # and no goal phrase exists, use start emotion as target if applicable
    if not target_emotion and start_emotion:
        if start_emotion in ("sad", "longing"):
            target_emotion = "sad"
        elif start_emotion in TARGET_EMOTION_KEYWORDS:
            target_emotion = start_emotion

    return {
        "raw_prompt": prompt,
        "raga": raga,
        "is_raga_supported": is_supported,
        "raw_raga_match": raw_raga,
        "start_emotion": start_emotion,
        "target_emotion": target_emotion,
    }

def retrieve_clip(
    raga: Optional[str] = None,
    target_emotion: Optional[str] = None,
    seed: Any = 0,
    index_csv: str = "dataset_index.csv",
    is_supported: bool = True
) -> Dict[str, Any]:
    """
    Exact-match clip retrieval:
    1. If raga is unsupported: return 'Supported ragas: Yaman, Bhupali, Bhairav, Madhuvanti, Shudh Sarang.'
    2. If no target emotion: return 'Please specify a target emotion. Supported emotions: ...'
    3. If no raga given: pick a raga supporting target_emotion (by seed).
    4. If raga does not support target emotion: play nothing and return:
       '{Raga} doesn\'t support {emotion}. It supports: {supported_emotions}.'
    5. Inside raga: sort by energy:
       - happy, energetic, light -> top third (most energetic)
       - peaceful, sad, devotional, romantic -> bottom third (calmest)
       - serious -> whole raga
       Choose within set using prompt seed (same prompt = same clip).
    """
    supported_ragas_display = "Yaman, Bhupali, Bhairav, Madhuvanti, Shudh Sarang"

    # 1. Unsupported raga check
    if not is_supported or (raga and raga not in SUPPORTED_RAGAS):
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "message": f"Supported ragas: {supported_ragas_display}."
        }

    # 2. Target emotion check
    if not target_emotion:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": None,
            "message": f"Please specify a target emotion. Supported emotions: {', '.join(ALL_CANONICAL_EMOTIONS)}."
        }

    if target_emotion not in ALL_CANONICAL_EMOTIONS:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "message": f"Emotion '{target_emotion}' is not supported. Supported emotions: {', '.join(ALL_CANONICAL_EMOTIONS)}."
        }

    # 3. If no raga given: pick a raga that supports target emotion
    if not raga:
        matching_ragas = sorted([r for r, ems in SUPPORTED_RAGAS.items() if target_emotion in ems])
        if not matching_ragas:
            return {
                "success": False,
                "clip": None,
                "raga": None,
                "target_emotion": target_emotion,
                "message": f"No raga found that supports emotion '{target_emotion}'."
            }
        seed_hash = int(hashlib.sha256(str(seed).encode("utf-8")).hexdigest(), 16)
        raga = matching_ragas[seed_hash % len(matching_ragas)]

    # 4. RAGA + EMOTION MATCH CHECK (NO SUBSTITUTION)
    supported_emotions = SUPPORTED_RAGAS[raga]
    if target_emotion not in supported_emotions:
        raga_disp = RAGA_DISPLAY_NAMES.get(raga, raga.title())
        msg = f"{raga_disp} doesn't support {target_emotion}. It supports: {', '.join(supported_emotions)}."
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "message": msg
        }

    # 5. CLIP CHOICE INSIDE THE RAGA (Energy-based sorting & slicing)
    records = load_dataset_index(index_csv)
    if not records:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "message": f"Dataset index '{index_csv}' not found or empty."
        }

    # Filter all clips for this raga
    raga_clips = [rec for rec in records if rec["raga"] == raga]
    if not raga_clips:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "message": f"No clips found for raga '{raga}'."
        }

    # Sort clips by energy ascending (0 is lowest energy, -1 is highest energy)
    raga_clips.sort(key=lambda x: x["energy"])
    n = len(raga_clips)
    third = max(1, n // 3)

    if target_emotion in HIGH_ENERGY_EMOTIONS:
        # Top third (most energetic)
        candidate_pool = raga_clips[-third:]
    elif target_emotion in CALM_EMOTIONS:
        # Bottom third (calmest)
        candidate_pool = raga_clips[:third]
    elif target_emotion == "serious":
        # Whole raga
        candidate_pool = raga_clips
    else:
        candidate_pool = raga_clips

    # Deterministic choice using seed hash (same prompt = same clip)
    seed_hash = int(hashlib.sha256(str(seed).encode("utf-8")).hexdigest(), 16)
    chosen_clip = candidate_pool[seed_hash % len(candidate_pool)]

    return {
        "success": True,
        "clip": chosen_clip,
        "raga": raga,
        "target_emotion": target_emotion,
        "message": f"Playing real recording for raga '{RAGA_DISPLAY_NAMES[raga]}' matching emotion '{target_emotion}'."
    }

def handle_prompt(prompt: str, index_csv: str = "dataset_index.csv") -> Dict[str, Any]:
    """Full workflow: parse prompt, exact validate, and retrieve matching clip."""
    parsed = parse_prompt(prompt)
    retrieval = retrieve_clip(
        raga=parsed["raga"],
        target_emotion=parsed["target_emotion"],
        seed=prompt,
        index_csv=index_csv,
        is_supported=parsed["is_raga_supported"]
    )
    result = {
        "prompt": prompt,
        "detected_raga": retrieval.get("raga") or parsed["raga"],
        "is_raga_supported": parsed["is_raga_supported"],
        "start_emotion": parsed["start_emotion"],
        "target_emotion": retrieval.get("target_emotion") or parsed["target_emotion"],
        "success": retrieval["success"],
        "message": retrieval["message"],
        "clip": retrieval.get("clip"),
    }
    return result
