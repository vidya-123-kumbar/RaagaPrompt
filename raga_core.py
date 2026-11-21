"""
raga_core.py - Exact-match retrieval and parsing for 25 Indian Classical Ragas.
Plays a clip ONLY when the detected raga supports the target emotion exactly.
No substitution, no closest-match, no notes.
"""

import os
import re
import csv
import hashlib
from typing import Dict, List, Optional, Tuple, Any

SUPPORTED_RAGAS = {
    # Existing 5
    "yaman": ["peaceful", "romantic", "devotional"],
    "bhupali": ["happy", "peaceful"],
    "bhairav": ["devotional", "serious", "peaceful"],
    "madhuvanti": ["romantic", "sad"],
    "shudh_sarang": ["happy", "light", "energetic"],
    # 20 new ragas
    "bhimpalasi": ["romantic", "peaceful"],
    "desh": ["romantic", "light"],
    "kafi": ["light", "romantic"],
    "bageshree": ["romantic", "sad"],
    "durga": ["peaceful", "devotional"],
    "marwa": ["serious", "sad"],
    "bihag": ["romantic", "peaceful"],
    "todi": ["serious", "devotional"],
    "shree": ["serious", "devotional"],
    "puriya_dhanashree": ["serious", "sad"],
    "kedar": ["devotional", "peaceful"],
    "darbari_kanada": ["serious", "peaceful"],
    "jaunpuri": ["sad", "serious"],
    "malkauns": ["serious", "devotional"],
    "bilawal": ["happy", "peaceful"],
    "jog": ["romantic", "peaceful"],
    "lalit": ["devotional", "serious"],
    "shankara": ["energetic", "serious"],
    "miya_malhar": ["romantic", "peaceful"],
    "hamsadhwani": ["happy", "light"],
}

RAGA_DISPLAY_NAMES = {
    "yaman": "Yaman",
    "bhupali": "Bhupali",
    "bhairav": "Bhairav",
    "madhuvanti": "Madhuvanti",
    "shudh_sarang": "Shudh Sarang",
    "bhimpalasi": "Bhimpalasi",
    "desh": "Desh",
    "kafi": "Kafi",
    "bageshree": "Bageshree",
    "durga": "Durga",
    "marwa": "Marwa",
    "bihag": "Bihag",
    "todi": "Todi",
    "shree": "Shree",
    "puriya_dhanashree": "Puriya Dhanashree",
    "kedar": "Kedar",
    "darbari_kanada": "Darbari Kanada",
    "jaunpuri": "Jaunpuri",
    "malkauns": "Malkauns",
    "bilawal": "Bilawal",
    "jog": "Jog",
    "lalit": "Lalit",
    "shankara": "Shankara",
    "miya_malhar": "Miya Malhar",
    "hamsadhwani": "Hamsadhwani",
}

ALL_CANONICAL_EMOTIONS = [
    "peaceful", "romantic", "devotional", "happy", "serious", "sad", "light", "energetic"
]

HIGH_ENERGY_EMOTIONS = {"happy", "energetic", "light"}
CALM_EMOTIONS = {"peaceful", "sad", "devotional", "romantic"}

# Flag to switch between synthesized tunes and recorded dataset clips
USE_GENERATED = True

UNSUPPORTED_RAGA_NAMES = [
    "bhairavi", "hameer", "khamaj", "shivaranjini", "shivaranjani",
    "shankarabharanam", "tilak kamod", "purvi", "asavari", "charukeshi",
    "ahiri", "kalavati", "chayanat", "pilu", "maru bihag"
]

RAGA_SYNONYMS = {
    "bhimpalasi": ["bhimpalasi", "bhimpalashi"],
    "desh": ["desh", "des"],
    "kafi": ["kafi"],
    "bageshree": ["bageshree", "bageshri", "bageshwari"],
    "durga": ["durga"],
    "marwa": ["marwa", "marva"],
    "bihag": ["bihag"],
    "todi": ["todi", "toddi"],
    "shree": ["shree", "shri"],
    "puriya_dhanashree": ["puriya dhanashree", "puriyadhanashree", "puriya dhanashri", "puriya_dhanashree"],
    "kedar": ["kedar", "kedara"],
    "darbari_kanada": ["darbari kanada", "darbari kannada", "darbari", "darbari_kanada"],
    "jaunpuri": ["jaunpuri"],
    "malkauns": ["malkauns"],
    "bilawal": ["alhaiya bilawal", "bilawal"],
    "jog": ["jog"],
    "lalit": ["lalit"],
    "shankara": ["shankara", "shankra"],
    "miya_malhar": ["miya ki malhar", "miya malhar", "miya_malhar"],
    "hamsadhwani": ["hamsadhwani", "hansadhwani", "hamsadhvani"],
    "yaman": ["yaman", "aimen", "iman", "kalyan"],
    "bhupali": ["bhupali", "bhoopali", "bhoop", "bhup", "bhopali"],
    "bhairav": ["bhairav", "bhairava"],
    "madhuvanti": ["madhuvanti", "madhuwanti", "madhuvamti"],
    "shudh_sarang": ["shudh sarang", "shuddh sarang", "shuddha sarang", "shudh_sarang", "shudhsarang", "shuddhasarang"],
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

def load_dataset_index(csv_path="dataset_index.csv") -> List[Dict[str, Any]]:
    records = []
    if not os.path.exists(csv_path):
        return records

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clip_path = row["clip_file"].replace("\\", "/")
            records.append({
                "clip_file": clip_path,
                "raga": row["raga"],
                "duration": float(row["duration"]),
                "tempo": float(row["tempo"]),
                "energy": float(row["energy"]),
                "source_file": row.get("source_file", clip_path),
            })
    return records

def detect_raga_in_text(text: str) -> Tuple[Optional[str], bool, Optional[str]]:
    """
    Returns (detected_raga_or_name, is_supported, matched_raw_name).
    Whole words only, longest name first, case-insensitive.
    Checks unsupported names first so 'Bhairavi' never matches 'bhairav',
    'shankarabharanam' never matches 'shankara', etc.
    'shree' never matches inside bageshree or puriya dhanashree due to whole words & longest first.
    """
    lower = text.lower()

    # 1. Check unsupported ragas FIRST (longest first, whole words)
    unsupp_sorted = sorted(UNSUPPORTED_RAGA_NAMES, key=len, reverse=True)
    for unsupp in unsupp_sorted:
        pat = r"\b(?:raga|raag|using)?\s*" + re.escape(unsupp).replace(r"\ ", r"\s+") + r"\b"
        m = re.search(pat, lower)
        if m:
            return unsupp, False, m.group(0)

    # 2. Flatten all supported aliases, sorted longest first
    all_supported_aliases = []
    for raga_id, aliases in RAGA_SYNONYMS.items():
        for alias in aliases:
            all_supported_aliases.append((len(alias), alias, raga_id))
    all_supported_aliases.sort(key=lambda x: x[0], reverse=True)

    for _, alias, raga_id in all_supported_aliases:
        alias_regex = re.escape(alias).replace(r"\ ", r"\s+").replace("_", r"[\s_]*")
        pat = r"\b(?:raga|raag|using)?\s*" + alias_regex + r"\b"
        m = re.search(pat, lower)
        if m:
            # Extra safety checks
            if raga_id == "bhairav" and "bhairavi" in lower:
                return "bhairavi", False, "bhairavi"
            if raga_id == "shankara" and "shankarabharanam" in lower:
                return "shankarabharanam", False, "shankarabharanam"
            return raga_id, True, m.group(0)

    # 3. Check for any other unlisted raga explicitly named (e.g. 'raga <name>', 'raag <name>', 'using <name>')
    generic_raga_match = re.search(r"\b(?:raga|raag|using)\s+([a-z]+)\b", lower)
    if generic_raga_match:
        cand = generic_raga_match.group(1)
        if cand not in ("for", "to", "please", "now", "tonight", "music", "song", "clip", "some"):
            return cand, False, cand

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
    raga, is_supported, raw_raga = detect_raga_in_text(prompt)
    start_emotion, start_span = detect_start_emotion_with_span(prompt)
    target_emotion = detect_target_emotion(prompt, exclude_span=start_span)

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
    1. If raga is unsupported: return 'Supported ragas: ...'
    2. If no target emotion: return 'Please specify a target emotion. Supported emotions: ...'
    3. If no raga given: pick a raga supporting target_emotion (by seed).
    4. If raga does not support target emotion: play nothing.
    5. Inside raga: sort by energy:
       - If raga has < 3 clips: cannot split into energy thirds, use all clips.
       - Otherwise:
         - happy, energetic, light -> top third (most energetic)
         - peaceful, sad, devotional, romantic -> bottom third (calmest)
         - serious -> whole raga
       Choose within candidate set using prompt seed (same prompt = same clip).
    """
    supported_ragas_display = ", ".join(RAGA_DISPLAY_NAMES[r] for r in sorted(SUPPORTED_RAGAS.keys()))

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

    # 5. TUNE GENERATION OR RECORDED CLIP RETRIEVAL
    if USE_GENERATED:
        from tune_engine import get_or_generate_tune_clip
        clip = get_or_generate_tune_clip(raga, target_emotion, seed)
        raga_disp = RAGA_DISPLAY_NAMES.get(raga, raga.title())
        return {
            "success": True,
            "clip": clip,
            "raga": raga,
            "target_emotion": target_emotion,
            "message": f"Playing generated tune for raga '{raga_disp}' matching emotion '{target_emotion}'."
        }

    # 6. RECORDED CLIP CHOICE INSIDE THE RAGA (Energy-based sorting & slicing)
    records = load_dataset_index(index_csv)
    if not records:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "message": f"Dataset index '{index_csv}' not found or empty."
        }

    raga_clips = [rec for rec in records if rec["raga"] == raga]
    if not raga_clips:
        return {
            "success": False,
            "clip": None,
            "raga": raga,
            "target_emotion": target_emotion,
            "message": f"No clips found for raga '{raga}'."
        }

    raga_clips.sort(key=lambda x: x["energy"])
    n = len(raga_clips)

    if n < 3:
        # Small ragas: fewer than 3 clips cannot be split into energy thirds, so use all of its clips
        candidate_pool = raga_clips
    elif target_emotion in HIGH_ENERGY_EMOTIONS:
        third = n // 3
        candidate_pool = raga_clips[-third:]
    elif target_emotion in CALM_EMOTIONS:
        third = n // 3
        candidate_pool = raga_clips[:third]
    elif target_emotion == "serious":
        candidate_pool = raga_clips
    else:
        candidate_pool = raga_clips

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
