"""
test_raga_core.py - Unit tests for 19 Indian Classical Ragas exact-match retrieval,
raga parsing, spelling aliases, edge cases, energy slicing, and deterministic playback.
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

def test_every_supported_raga_and_emotion_pair_plays_clip_from_that_raga():
    """Verify every valid (raga, emotion) pair for all 19 ragas plays a clip from that raga."""
    assert len(SUPPORTED_RAGAS) == 19, f"Expected 19 ragas, found {len(SUPPORTED_RAGAS)}"
    for raga, emotions in SUPPORTED_RAGAS.items():
        for emotion in emotions:
            res = retrieve_clip(raga=raga, target_emotion=emotion, seed=f"seed_{raga}_{emotion}")
            assert res["success"] is True, f"Failed for {raga} - {emotion}: {res['message']}"
            clip = res["clip"]
            assert clip is not None
            assert clip["raga"] == raga, f"Clip raga {clip['raga']} != requested {raga}"
            assert os.path.exists(clip["clip_file"]), f"File {clip['clip_file']} must exist"

def test_unsupported_emotion_for_new_raga_plays_nothing():
    """Verify an unsupported emotion for a new raga plays nothing."""
    # Malkauns supports serious, devotional -> happy should fail
    res_malkauns = handle_prompt("make me happy using Malkauns")
    assert res_malkauns["success"] is False
    assert res_malkauns["clip"] is None
    assert res_malkauns["detected_raga"] == "malkauns"

    # Marwa supports serious, sad -> happy should fail
    res_marwa = handle_prompt("I am crying, make me happy using Marwa")
    assert res_marwa["success"] is False
    assert res_marwa["clip"] is None
    assert res_marwa["detected_raga"] == "marwa"

    # Jaunpuri supports sad, serious -> romantic should fail
    res_jaunpuri = handle_prompt("feel romantic using Jaunpuri")
    assert res_jaunpuri["success"] is False
    assert res_jaunpuri["clip"] is None
    assert res_jaunpuri["detected_raga"] == "jaunpuri"

def test_bhairav_never_matches_bhairavi():
    """Verify 'Bhairav' never matches 'Bhairavi', and 'Bhairavi' stays unsupported."""
    raga1, is_supp1, _ = detect_raga_in_text("Play raga Bhairav please")
    assert raga1 == "bhairav"
    assert is_supp1 is True

    raga2, is_supp2, _ = detect_raga_in_text("Play raga Bhairavi please")
    assert raga2 == "bhairavi"
    assert is_supp2 is False

    res = handle_prompt("play Bhairavi to feel peaceful")
    assert res["success"] is False
    assert res["clip"] is None

def test_unsupported_ragas_stay_unsupported_and_play_nothing():
    """Verify Bhairavi, Hameer, Khamaj, Shivaranjini and unlisted ragas stay unsupported and play nothing."""
    for unsupp in ["Bhairavi", "Hameer", "Khamaj", "Shivaranjini", "Tilak Kamod", "UnknownRaga"]:
        prompt = f"make me happy using {unsupp}"
        res = handle_prompt(prompt)
        assert res["success"] is False, f"Expected {unsupp} to play nothing"
        assert res["clip"] is None

def test_accepted_spelling_aliases():
    """Verify all accepted spelling variations for the remaining ragas."""
    spelling_tests = [
        ("play bhimpalasi for peace", "bhimpalasi"),
        ("play bhimpalashi for peace", "bhimpalasi"),
        ("play desh for romance", "desh"),
        ("play des for romance", "desh"),
        ("play kafi for romance", "kafi"),
        ("play durga for devotion", "durga"),
        ("play marwa for serious mood", "marwa"),
        ("play marva for serious mood", "marwa"),
        ("play bihag for peace", "bihag"),
        ("play todi for devotion", "todi"),
        ("play toddi for devotion", "todi"),
        ("play kedar for devotion", "kedar"),
        ("play kedara for devotion", "kedar"),
        ("play darbari kanada for peace", "darbari_kanada"),
        ("play darbari for peace", "darbari_kanada"),
        ("play darbari kannada for peace", "darbari_kanada"),
        ("play jaunpuri for sadness", "jaunpuri"),
        ("play malkauns for devotion", "malkauns"),
        ("play lalit for devotion", "lalit"),
        ("play miya malhar for romance", "miya_malhar"),
        ("play miya ki malhar for romance", "miya_malhar"),
        ("play hamsadhwani for happiness", "hamsadhwani"),
        ("play hansadhwani for happiness", "hamsadhwani"),
        ("play hamsadhvani for happiness", "hamsadhwani"),
        ("play bhoop for peace", "bhupali"),
        ("play ragaYaman for peace", "yaman"),
        ("play shuddh sarang for happiness", "shudh_sarang"),
    ]

    for prompt, expected_raga in spelling_tests:
        raga, is_supp, _ = detect_raga_in_text(prompt)
        assert is_supp is True, f"Failed support check for '{prompt}'"
        assert raga == expected_raga, f"Prompt '{prompt}' detected '{raga}', expected '{expected_raga}'"

def test_same_prompt_gives_same_clip():
    """Verify deterministic retrieval given the same prompt."""
    prompts = [
        "I am stressed, play raga Yaman to feel calm",
        "make me happy using Bhupali",
        "make me serious using Malkauns",
        "make me romantic using Bhimpalasi",
        "make me happy using Hamsadhwani",
    ]
    for p in prompts:
        res1 = handle_prompt(p)
        res2 = handle_prompt(p)
        assert res1["success"] is True, f"Prompt failed: {p}"
        assert res2["success"] is True, f"Prompt failed: {p}"
        assert res1["clip"]["clip_file"] == res2["clip"]["clip_file"]

def test_bageshree_removed_plays_nothing():
    """Verify Bageshree is completely removed and plays nothing."""
    res = handle_prompt("I am sad, make me romantic using Bageshree")
    assert res["success"] is False
    assert res["clip"] is None

def test_removed_five_ragas_play_nothing():
    """Verify Bilawal, Jog, Puriya Dhanashree, Shankara, and Shree play nothing."""
    prompts = [
        "make me happy using Bilawal",
        "make me romantic using Jog",
        "make me serious using Puriya Dhanashree",
        "make me energetic using Shankara",
        "make me serious using Shree",
    ]
    for p in prompts:
        res = handle_prompt(p)
        assert res["success"] is False, f"Expected {p} to play nothing"
        assert res["clip"] is None, f"Expected {p} to have no clip"

def test_small_ragas_use_all_clips():
    """Verify a raga with fewer than 3 clips uses all its clips without index slicing failure."""
    res_malkauns_ser = retrieve_clip(raga="malkauns", target_emotion="serious", seed="test_seed_1")
    assert res_malkauns_ser["success"] is True
    assert res_malkauns_ser["clip"]["raga"] == "malkauns"

    res_malkauns_dev = retrieve_clip(raga="malkauns", target_emotion="devotional", seed="test_seed_2")
    assert res_malkauns_dev["success"] is True
    assert res_malkauns_dev["clip"]["raga"] == "malkauns"
