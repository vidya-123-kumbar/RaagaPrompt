"""
test_raga_core.py - Unit tests for 25 Indian Classical Ragas exact-match retrieval,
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
    """Verify every valid (raga, emotion) pair for all 25 ragas plays a clip from that raga."""
    assert len(SUPPORTED_RAGAS) == 25, f"Expected 25 ragas, found {len(SUPPORTED_RAGAS)}"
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

    # Bilawal supports happy, peaceful -> sad should fail
    res_bilawal = handle_prompt("I am crying, make me sad using Bilawal")
    assert res_bilawal["success"] is False
    assert res_bilawal["clip"] is None
    assert res_bilawal["detected_raga"] == "bilawal"

    # Shankara supports energetic, serious -> romantic should fail
    res_shankara = handle_prompt("feel romantic using Shankara")
    assert res_shankara["success"] is False
    assert res_shankara["clip"] is None
    assert res_shankara["detected_raga"] == "shankara"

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

def test_shree_does_not_match_inside_bageshree_or_puriya_dhanashree():
    """Verify 'shree' does not match inside bageshree or puriya dhanashree."""
    # Bageshree
    raga_bag, is_supp_bag, _ = detect_raga_in_text("I love bageshree so much")
    assert raga_bag == "bageshree"
    assert is_supp_bag is True

    # Puriya Dhanashree
    raga_pd, is_supp_pd, _ = detect_raga_in_text("play puriya dhanashree please")
    assert raga_pd == "puriya_dhanashree"
    assert is_supp_pd is True

    # Standalone Shree
    raga_shree, is_supp_shree, _ = detect_raga_in_text("play shree please")
    assert raga_shree == "shree"
    assert is_supp_shree is True

def test_shankara_does_not_match_shankarabharanam():
    """Verify 'shankara' must not match 'shankarabharanam'."""
    raga, is_supp, _ = detect_raga_in_text("play shankarabharanam please")
    assert raga != "shankara"
    assert is_supp is False

    res = handle_prompt("play shankarabharanam to feel peaceful")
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
    """Verify all accepted spelling variations for the ragas in step 5."""
    spelling_tests = [
        ("play bhimpalasi for peace", "bhimpalasi"),
        ("play bhimpalashi for peace", "bhimpalasi"),
        ("play desh for romance", "desh"),
        ("play des for romance", "desh"),
        ("play kafi for romance", "kafi"),
        ("play bageshree for romance", "bageshree"),
        ("play bageshri for romance", "bageshree"),
        ("play bageshwari for romance", "bageshree"),
        ("play durga for devotion", "durga"),
        ("play marwa for serious mood", "marwa"),
        ("play marva for serious mood", "marwa"),
        ("play bihag for peace", "bihag"),
        ("play todi for devotion", "todi"),
        ("play toddi for devotion", "todi"),
        ("play shree for devotion", "shree"),
        ("play shri for devotion", "shree"),
        ("play puriya dhanashree for sadness", "puriya_dhanashree"),
        ("play puriyadhanashree for sadness", "puriya_dhanashree"),
        ("play puriya dhanashri for sadness", "puriya_dhanashree"),
        ("play kedar for devotion", "kedar"),
        ("play kedara for devotion", "kedar"),
        ("play darbari kanada for peace", "darbari_kanada"),
        ("play darbari for peace", "darbari_kanada"),
        ("play darbari kannada for peace", "darbari_kanada"),
        ("play jaunpuri for sadness", "jaunpuri"),
        ("play malkauns for devotion", "malkauns"),
        ("play bilawal for joy", "bilawal"),
        ("play alhaiya bilawal for joy", "bilawal"),
        ("play jog for romance", "jog"),
        ("play lalit for devotion", "lalit"),
        ("play shankara for energy", "shankara"),
        ("play shankra for energy", "shankara"),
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
    """Verify deterministic retrieval given the same prompt (for both multi-clip and small ragas)."""
    prompts = [
        "I am stressed, play raga Yaman to feel calm",
        "make me energetic using Shankara",
        "make me serious using Malkauns",
        "I am sad, make me romantic using Bageshree",
        "make me happy using Hamsadhwani",
    ]
    for p in prompts:
        res1 = handle_prompt(p)
        res2 = handle_prompt(p)
        assert res1["success"] is True, f"Prompt failed: {p}"
        assert res2["success"] is True, f"Prompt failed: {p}"
        assert res1["clip"]["clip_file"] == res2["clip"]["clip_file"]

def test_small_ragas_use_all_clips():
    """Verify a raga with fewer than 3 clips uses all its clips without index slicing failure."""
    res_bag_rom = retrieve_clip(raga="bageshree", target_emotion="romantic", seed="test_seed_1")
    assert res_bag_rom["success"] is True
    assert res_bag_rom["clip"]["raga"] == "bageshree"

    res_bag_sad = retrieve_clip(raga="bageshree", target_emotion="sad", seed="test_seed_2")
    assert res_bag_sad["success"] is True
    assert res_bag_sad["clip"]["raga"] == "bageshree"
