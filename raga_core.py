"""
raga_core.py - Core logic for raga & emotion parsing, validation, and deterministic clip retrieval.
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

ALL_CANONICAL_EMOTIONS = [
    "peaceful", "romantic", "devotional", "happy", "serious", "sad", "light", "energetic"
]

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
            group = overrides.get(clip_path, overrides.get(base_name, row["group"]))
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
    # Check shudh_sarang before others
    for raga_id, aliases in [
        ("shudh_sarang", RAGA_SYNONYMS["shudh_sarang"]),
        ("bhupali", RAGA_SYNONYMS["bhupali"]),
        ("bhairav", RAGA_SYNONYMS["bhairav"]),
        ("madhuvanti", RAGA_SYNONYMS["madhuvanti"]),
        ("yaman", RAGA_SYNONYMS["yaman"]),
    ]:
        for alias in aliases:
            # Handle space variations (e.g. shudh sarang, shudhsarang)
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

def detect_start_emotion(text: str) -> Optional[str]:
    """Detects starting emotion from text vocabulary, prioritizing phrases after 'I am', 'feeling', etc."""
    lower = text.lower()

    # Check for explicit start markers first
    marker_patterns = [
        r"(?:i\s+am|i'm|im|feeling|feel|felt|been|started\s+as)\s+([a-z]+)",
        r"(?:from|started\s+with)\s+([a-z]+)",
    ]
    for mp in marker_patterns:
        matches = re.findall(mp, lower)
        for cand in matches:
            for sem in START_EMOTIONS:
                if cand == sem:
                    return normalize_start_emotion(sem)

    # General search across vocabulary
    for sem in START_EMOTIONS:
        pattern = r"\b" + re.escape(sem) + r"\b"
        if re.search(pattern, lower):
            return normalize_start_emotion(sem)

    return None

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

def detect_target_emotion(text: str, raga: Optional[str] = None) -> Optional[str]:
    """
    Detects target emotion from text. Maps to one of:
    peaceful, romantic, devotional, happy, serious, sad, light, energetic.
    Treats 'calm' as 'peaceful' and 'longing' as 'sad'.
    """
    lower = text.lower()

    # Look for goal markers first (e.g., "to feel calm", "for romance", "happy mood")
    goal_patterns = [
        r"(?:to\s+feel|to\s+be|for|want|need|seek|seeking|bring|reach|desire)\s+([a-z]+)",
        r"(?:mood|vibe|state|atmosphere)\s*(?:of|is|:)?\s*([a-z]+)",
        r"([a-z]+)\s+(?:mood|vibe|state|feeling|atmosphere)",
        r"(?:play|hear)\s+(?:something\s+)?([a-z]+)",
    ]

    for gp in goal_patterns:
        matches = re.finditer(gp, lower)
        for m in matches:
            cand = m.group(1)
            for canon, kws in TARGET_EMOTION_KEYWORDS.items():
                if cand in kws:
                    return canon

    # Scan for all keyword matches with their positions
    matches = []
    for canon, kws in TARGET_EMOTION_KEYWORDS.items():
        for kw in kws:
            for m in re.finditer(r"\b" + re.escape(kw) + r"\b", lower):
                matches.append((m.start(), canon, kw))

    if not matches:
        return None

    # If raga is specified and multiple candidates exist, prioritize emotions supported by that raga
    if raga and raga in SUPPORTED_RAGAS:
        raga_supported = SUPPORTED_RAGAS[raga]
        supported_matches = [m for m in matches if m[1] in raga_supported]
        if supported_matches:
            # Pick the latest supported mention (usually the target goal)
            supported_matches.sort(key=lambda x: x[0], reverse=True)
            return supported_matches[0][1]

    # Otherwise return the last mentioned emotion (standard for goal/intent)
    matches.sort(key=lambda x: x[0], reverse=True)
    return matches[0][1]

def parse_prompt(prompt: str) -> Dict[str, Any]:
    """
    Parses a user prompt:
    Detects raga (or unsupported raga), start emotion, and target emotion.
    """
    raga, is_supported, raw_raga = detect_raga_in_text(prompt)
    start_emotion = detect_start_emotion(prompt)
    target_emotion = detect_target_emotion(prompt, raga=raga if is_supported else None)

    # If start emotion was detected but no separate target emotion, check if start emotion
    # was meant as target or vice versa (e.g., "play sad madhuvanti")
    if not target_emotion and start_emotion:
        if start_emotion in ("sad", "longing"):
            target_emotion = "sad"

    return {
        "raw_prompt": prompt,
        "raga": raga,
        "is_raga_supported": is_supported,
        "raw_raga_match": raw_raga,
        "start_emotion": start_emotion,
        "target_emotion": target_emotion,
    }

def get_group_for_raga_emotion(raga: str, target_emotion: str) -> Optional[str]:
    """
    Determines group in dataset_clips:
    - Bhupali: 'happy' vs 'peaceful'
    - Bhairav: 'serious' vs 'peaceful_devotional'
    - Madhuvanti, Yaman, Shudh Sarang: 'all'
    """
    if raga == "bhupali":
        if target_emotion == "happy":
            return "happy"
        elif target_emotion == "peaceful":
            return "peaceful"
        return None
    elif raga == "bhairav":
        if target_emotion == "serious":
            return "serious"
        elif target_emotion in ("devotional", "peaceful"):
            return "peaceful_devotional"
        return None
    elif raga in ("madhuvanti", "yaman", "shudh_sarang"):
        if target_emotion in SUPPORTED_RAGAS.get(raga, []):
            return "all"
        return None
    return None

def retrieve_clip(
    raga: Optional[str] = None,
    target_emotion: Optional[str] = None,
    seed: Any = 0,
    index_csv: str = "dataset_index.csv",
    is_supported: bool = True
) -> Dict[str, Any]:
    """
    Retrieves a clip deterministically based on hash of seed (prompt).
    Enforces all raga, emotion, and grouping rules.
    """
    supported_list_str = ", ".join(sorted(SUPPORTED_RAGAS.keys()))

    # 1. Unsupported raga check
    if not is_supported or (raga and raga not in SUPPORTED_RAGAS):
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "group": None,
            "message": f"This version supports only the 5 listed ragas: {supported_list_str}."
        }

    # 2. Target emotion check
    if not target_emotion:
        if raga:
            supported = SUPPORTED_RAGAS[raga]
            target_emotion = supported[0]
        else:
            return {
                "success": False,
                "clip": None,
                "raga": raga,
                "target_emotion": None,
                "group": None,
                "message": f"Please specify an emotion. Supported emotions are: {', '.join(ALL_CANONICAL_EMOTIONS)}."
            }

    if target_emotion not in ALL_CANONICAL_EMOTIONS:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "group": None,
            "message": f"Emotion '{target_emotion}' is not supported. Supported emotions are: {', '.join(ALL_CANONICAL_EMOTIONS)}."
        }

    # 3. If no raga given: pick a raga that supports the target emotion
    if not raga:
        matching_ragas = [r for r, ems in SUPPORTED_RAGAS.items() if target_emotion in ems]
        if not matching_ragas:
            return {
                "success": False,
                "clip": None,
                "raga": None,
                "target_emotion": target_emotion,
                "group": None,
                "message": f"No raga found that supports emotion '{target_emotion}'."
            }
        # Choose deterministically using seed
        seed_hash = int(hashlib.sha256(str(seed).encode("utf-8")).hexdigest(), 16)
        raga = matching_ragas[seed_hash % len(matching_ragas)]

    # 4. If raga does not support the emotion:
    # "play nothing and return a message listing that raga's supported emotions and which ragas support the requested emotion."
    supported_emotions_for_raga = SUPPORTED_RAGAS[raga]
    if target_emotion not in supported_emotions_for_raga:
        other_ragas = [r for r, ems in SUPPORTED_RAGAS.items() if target_emotion in ems]
        other_ragas_str = ", ".join(other_ragas) if other_ragas else "none"
        msg = (
            f"Raga '{raga}' does not support emotion '{target_emotion}'. "
            f"Supported emotions for '{raga}': {', '.join(supported_emotions_for_raga)}. "
            f"Ragas supporting '{target_emotion}': {other_ragas_str}."
        )
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "group": None,
            "message": msg
        }

    # 5. Determine matching group
    target_group = get_group_for_raga_emotion(raga, target_emotion)
    if not target_group:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "group": None,
            "message": f"Could not determine clip group for raga '{raga}' and emotion '{target_emotion}'."
        }

    # 6. Load clips from dataset_index.csv
    records = load_dataset_index(index_csv)
    if not records:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "group": target_group,
            "message": f"Dataset index '{index_csv}' not found or empty. Please run build_dataset_index.py first."
        }

    # Filter by raga and group
    matching_clips = [
        rec for rec in records
        if rec["raga"] == raga and (rec["group"] == target_group or rec["group"] == "all")
    ]

    if not matching_clips:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "group": target_group,
            "message": f"No clips found for raga '{raga}' in group '{target_group}'."
        }

    # Deterministic selection by seed hash
    seed_hash = int(hashlib.sha256(str(seed).encode("utf-8")).hexdigest(), 16)
    chosen_clip = matching_clips[seed_hash % len(matching_clips)]

    return {
        "success": True,
        "clip": chosen_clip,
        "raga": raga,
        "target_emotion": target_emotion,
        "group": chosen_clip["group"],
        "message": f"Playing real recording for raga '{raga}' matching emotion '{target_emotion}' (group '{chosen_clip['group']}')."
    }

def handle_prompt(prompt: str, index_csv: str = "dataset_index.csv") -> Dict[str, Any]:
    """Full workflow: parse prompt, validate, and retrieve matching clip."""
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
        "group": retrieval.get("group"),
    }
    return result
