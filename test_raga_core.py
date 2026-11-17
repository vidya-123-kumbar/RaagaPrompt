"""
test_raga_core.py - Unit tests for raga parsing, validation, grouping, and clip retrieval.
"""

import pytest
import os
from raga_core import (
    parse_prompt,
    detect_raga_in_text,
    retrieve_clip,
    handle_prompt,
    SUPPORTED_RAGAS,
    ALL_CANONICAL_EMOTIONS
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
    # "Bhairav" should detect bhairav as supported
    raga1, is_supp1, raw1 = detect_raga_in_text("Play raga Bhairav please")
    assert raga1 == "bhairav"
    assert is_supp1 is True

    # "Bhairavi" should be recognized as unsupported and NOT map to bhairav
    raga2, is_supp2, raw2 = detect_raga_in_text("Play raga Bhairavi please")
    assert raga2 == "bhairavi"
    assert is_supp2 is False

    # Mixed case / attached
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

def test_every_returned_clip_from_correct_raga_folder():
    """Verify clip_file path matches dataset_clips/<raga>/."""
    for raga, emotions in SUPPORTED_RAGAS.items():
        for emotion in emotions:
            res = retrieve_clip(raga=raga, target_emotion=emotion, seed="test_seed_42")
            assert res["success"] is True, f"Failed for {raga} - {emotion}: {res['message']}"
            clip = res["clip"]
            assert clip is not None
            expected_prefix = f"dataset_clips/{raga}/"
            assert clip["clip_file"].startswith(expected_prefix), (
                f"Clip {clip['clip_file']} does not start with {expected_prefix}"
            )
            assert clip["raga"] == raga

def test_bhupali_happy_vs_peaceful_different_groups():
    """Verify bhupali splits into happy (high energy/tempo) and peaceful (low energy/tempo)."""
    res_happy = retrieve_clip(raga="bhupali", target_emotion="happy", seed="test_seed_1")
    res_peaceful = retrieve_clip(raga="bhupali", target_emotion="peaceful", seed="test_seed_1")

    assert res_happy["success"] is True
    assert res_peaceful["success"] is True
    assert res_happy["group"] == "happy"
    assert res_peaceful["group"] == "peaceful"
    assert res_happy["clip"]["clip_file"] != res_peaceful["clip"]["clip_file"]

def test_bhairav_serious_vs_devotional_different_groups():
    """Verify bhairav splits into serious vs peaceful_devotional."""
    res_serious = retrieve_clip(raga="bhairav", target_emotion="serious", seed="test_seed_2")
    res_devotional = retrieve_clip(raga="bhairav", target_emotion="devotional", seed="test_seed_2")
    res_peaceful = retrieve_clip(raga="bhairav", target_emotion="peaceful", seed="test_seed_2")

    assert res_serious["success"] is True
    assert res_devotional["success"] is True
    assert res_peaceful["success"] is True

    assert res_serious["group"] == "serious"
    assert res_devotional["group"] == "peaceful_devotional"
    assert res_peaceful["group"] == "peaceful_devotional"

    assert res_serious["clip"]["clip_file"] != res_devotional["clip"]["clip_file"]

def test_every_supported_raga_and_emotion_pair_returns_clip():
    """Verify every valid (raga, emotion) pair returns a clip."""
    for raga, emotions in SUPPORTED_RAGAS.items():
        for emotion in emotions:
            res = retrieve_clip(raga=raga, target_emotion=emotion, seed="verification_seed")
            assert res["success"] is True, f"Expected success for {raga} with {emotion}"
            assert res["clip"] is not None
            assert os.path.exists(res["clip"]["clip_file"]), f"File {res['clip']['clip_file']} must exist on disk"

def test_unsupported_raga_and_unsupported_emotion_messages():
    """Verify clear, informative messages for unsupported ragas and unsupported emotions."""
    # 1. Unsupported raga
    res_unsupp = handle_prompt("Play raga Bhairavi to feel peaceful")
    assert res_unsupp["success"] is False
    assert "supports only the 5 listed ragas" in res_unsupp["message"]
    assert "bhairav" in res_unsupp["message"]

    # 2. Unsupported emotion for a raga (e.g. Yaman does not support sad)
    res_mismatch = handle_prompt("I am heartbroken, play raga Yaman to feel sad")
    assert res_mismatch["success"] is False
    assert "does not support emotion 'sad'" in res_mismatch["message"]
    assert "Supported emotions for 'yaman'" in res_mismatch["message"]
    assert "Ragas supporting 'sad': madhuvanti" in res_mismatch["message"]

    # 3. Direct retrieve_clip with invalid emotion
    res_invalid_emo = retrieve_clip(raga="yaman", target_emotion="furious")
    assert res_invalid_emo["success"] is False
    assert "not supported" in res_invalid_emo["message"]

def test_same_prompt_gives_same_clip():
    """Verify deterministic retrieval given the same prompt."""
    prompt = "I am stressed, play raga Yaman to feel calm"
    res1 = handle_prompt(prompt)
    res2 = handle_prompt(prompt)

    assert res1["success"] is True
    assert res2["success"] is True
    assert res1["clip"]["clip_file"] == res2["clip"]["clip_file"]
    assert res1["clip"]["source_file"] == res2["clip"]["source_file"]

def test_no_raga_given_picks_raga_supporting_target_emotion():
    """Verify that if no raga is given, a raga supporting the target emotion is picked."""
    # 'sad' is only supported by madhuvanti
    res = handle_prompt("I am weeping, please make me feel sad")
    assert res["success"] is True
    assert res["detected_raga"] == "madhuvanti"
    assert res["clip"]["raga"] == "madhuvanti"

    # 'energetic' is supported by shudh_sarang
    res2 = handle_prompt("I need something energetic to start my day")
    assert res2["success"] is True
    assert res2["detected_raga"] == "shudh_sarang"
    assert res2["clip"]["raga"] == "shudh_sarang"

def test_emotion_overrides_support(tmp_path):
    """Verify emotion_overrides.csv dynamically overrides clip group."""
    from raga_core import load_dataset_index
    # Create temporary override file
    test_override_file = tmp_path / "emotion_overrides.csv"
    test_override_file.write_text("clip_file,group\nbhairav1.wav,overridden_group\n", encoding="utf-8")

    records = load_dataset_index("dataset_index.csv", overrides_csv=str(test_override_file))
    matching = [r for r in records if "bhairav1.wav" in r["clip_file"]]
    assert len(matching) > 0
    assert matching[0]["group"] == "overridden_group"

