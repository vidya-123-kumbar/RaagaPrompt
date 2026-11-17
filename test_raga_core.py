"""
test_raga_core.py - Unit tests for exact-match retrieval, raga parsing, validation, and energy slicing.
"""

import pytest
import os
import csv
from raga_core import (
    parse_prompt,
    detect_raga_in_text,
    retrieve_clip,
    handle_prompt,
    SUPPORTED_RAGAS,
    ALL_CANONICAL_EMOTIONS,
    HIGH_ENERGY_EMOTIONS,
    CALM_EMOTIONS
)

def test_bhoop_maps_to_bhupali():
    """Verify alias 'bhoop' maps to 'bhupali'."""
    raga, is_supp, raw = detect_raga_in_text("play some bhoop for me")
    assert raga == "bhupali"
    assert is_supp is True

    parsed = parse_prompt("I feel restless, play bhoop to feel peaceful")
    assert parsed["raga"] == "bhupali"

def test_bhairav_does_not_map_to_bhairavi():
    """Verify 'Bhairav' does not map to Bhairavi, and 'Bhairavi' is detected as unsupported."""
    raga1, is_supp1, raw1 = detect_raga_in_text("Play raga Bhairav please")
    assert raga1 == "bhairav"
    assert is_supp1 is True

    raga2, is_supp2, raw2 = detect_raga_in_text("Play raga Bhairavi please")
    assert raga2 == "bhairavi"
    assert is_supp2 is False

    raga3, is_supp3, _ = detect_raga_in_text("listening to ragaBhairavi now")
    assert raga3 == "bhairavi"
    assert is_supp3 is False

def test_raga_yaman_with_no_spaces_maps_to_yaman():
    """Verify concatenations like 'ragaYaman' and 'usingBhoop' map correctly."""
    raga1, is_supp1, _ = detect_raga_in_text("I want ragaYaman tonight")
    assert raga1 == "yaman"
    assert is_supp1 is True

    raga2, is_supp2, _ = detect_raga_in_text("usingBhoop for relaxation")
    assert raga2 == "bhupali"
    assert is_supp2 is True

def test_every_supported_raga_and_emotion_pair_plays_clip_from_that_raga():
    """Verify every valid (raga, emotion) pair plays a clip from that raga."""
    for raga, emotions in SUPPORTED_RAGAS.items():
        for emotion in emotions:
            res = retrieve_clip(raga=raga, target_emotion=emotion, seed=f"seed_{raga}_{emotion}")
            assert res["success"] is True, f"Failed for {raga} - {emotion}: {res['message']}"
            clip = res["clip"]
            assert clip is not None
            assert clip["raga"] == raga, f"Clip raga {clip['raga']} != requested {raga}"
            assert os.path.exists(clip["clip_file"]), f"File {clip['clip_file']} must exist"

def test_unsupported_raga_plays_nothing_with_message():
    """Verify 'play Bhairavi to feel peaceful' plays nothing with expected message."""
    res = handle_prompt("play Bhairavi to feel peaceful")
    assert res["success"] is False
    assert res["clip"] is None
    assert "Supported ragas: Yaman, Bhupali, Bhairav, Madhuvanti, Shudh Sarang." in res["message"]

def test_unsupported_emotion_for_raga_plays_nothing_with_message():
    """Verify 'I am sad, make me happy using Madhuvanti' plays nothing with exact message."""
    res = handle_prompt("I am sad, make me happy using Madhuvanti")
    assert res["success"] is False
    assert res["clip"] is None
    assert res["target_emotion"] == "happy"
    assert res["start_emotion"] == "sad"
    assert "Madhuvanti doesn't support happy. It supports: romantic, sad." in res["message"]

def test_same_prompt_gives_same_clip():
    """Verify deterministic retrieval given the same prompt."""
    prompt = "I am stressed, play raga Yaman to feel calm"
    res1 = handle_prompt(prompt)
    res2 = handle_prompt(prompt)

    assert res1["success"] is True
    assert res2["success"] is True
    assert res1["clip"]["clip_file"] == res2["clip"]["clip_file"]

def test_no_raga_given_picks_raga_supporting_target_emotion():
    """Verify that when no raga is given, a raga supporting the target emotion is picked."""
    res_sad = handle_prompt("I am weeping, please make me feel sad")
    assert res_sad["success"] is True
    assert res_sad["detected_raga"] == "madhuvanti"
    assert res_sad["clip"]["raga"] == "madhuvanti"

    res_energy = handle_prompt("I need something energetic to start my day")
    assert res_energy["success"] is True
    assert res_energy["detected_raga"] == "shudh_sarang"
    assert res_energy["clip"]["raga"] == "shudh_sarang"

def test_energy_tier_slicing():
    """
    Verify energy tier slicing inside raga:
    - happy, energetic, light -> top third (highest energy)
    - peaceful, sad, devotional, romantic -> bottom third (lowest energy)
    """
    records = []
    with open("dataset_index.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            records.append({"raga": row["raga"], "energy": float(row["energy"])})

    # Test Bhupali: happy (top third) vs peaceful (bottom third)
    bhupali_records = sorted([r for r in records if r["raga"] == "bhupali"], key=lambda x: x["energy"])
    n = len(bhupali_records)
    third = max(1, n // 3)
    bottom_max_energy = bhupali_records[:third][-1]["energy"]
    top_min_energy = bhupali_records[-third:][0]["energy"]

    res_happy = retrieve_clip(raga="bhupali", target_emotion="happy", seed="test_seed_happy")
    res_peaceful = retrieve_clip(raga="bhupali", target_emotion="peaceful", seed="test_seed_peaceful")

    assert res_happy["clip"]["energy"] >= top_min_energy
    assert res_peaceful["clip"]["energy"] <= bottom_max_energy
    assert res_happy["clip"]["energy"] > res_peaceful["clip"]["energy"]
