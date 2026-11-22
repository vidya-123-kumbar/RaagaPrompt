"""
test_raga_core.py - Unit tests for 24 Indian Classical Ragas exact-match retrieval,
raga parsing, spelling aliases, edge cases, energy slicing, and tune engine generation.
"""

import pytest
import os
import csv
import numpy as np
from raga_core import (
    parse_prompt,
    detect_raga_in_text,
    retrieve_clip,
    handle_prompt,
    SUPPORTED_RAGAS,
    ALL_CANONICAL_EMOTIONS,
    HIGH_ENERGY_EMOTIONS,
    CALM_EMOTIONS,
    USE_GENERATED
)
from tune_engine import (
    generate_tune,
    swara_to_ratio,
    get_base_swara,
    load_raga_notes
)

def test_every_supported_raga_and_emotion_pair_plays_clip_from_that_raga():
    """Verify every valid (raga, emotion) pair for all 24 ragas plays/generates a clip from that raga."""
    assert len(SUPPORTED_RAGAS) == 24, f"Expected 24 ragas, found {len(SUPPORTED_RAGAS)}"
    for raga, emotions in SUPPORTED_RAGAS.items():
        for emotion in emotions:
            res = retrieve_clip(raga=raga, target_emotion=emotion, seed=f"seed_{raga}_{emotion}")
            assert res["success"] is True, f"Failed for {raga} - {emotion}: {res['message']}"
            clip = res["clip"]
            assert clip is not None
            assert clip["raga"] == raga, f"Clip raga {clip['raga']} != requested {raga}"
            assert os.path.exists(clip["clip_file"]), f"File {clip['clip_file']} must exist"

@pytest.mark.skipif(not USE_GENERATED, reason="Tune engine tests only run when USE_GENERATED is True")
def test_tune_generation_rules_for_all_ragas():
    """
    Verify for all supported raga + emotion pairs:
    1. First and last swaras are Sa.
    2. Every swara is in that raga's aaroh or avaroh.
    3. Every upward move is in the aaroh and every downward move is in the avaroh.
    4. Audio is not silent and duration lasts 30 to 34 s.
    """
    notes_db = load_raga_notes()
    for raga, emotions in SUPPORTED_RAGAS.items():
        raga_info = notes_db[raga]
        aaroh_b = set(get_base_swara(t) for t in raga_info["aaroh"])
        avaroh_b = set(get_base_swara(t) for t in raga_info["avaroh"])
        all_b = aaroh_b.union(avaroh_b)

        for emo in emotions:
            samples, sr, swaras = generate_tune(raga, emo, f"test_{raga}_{emo}")
            dur = len(samples) / sr

            assert 30.0 <= dur <= 34.0, f"{raga}-{emo}: duration {dur} not in [30, 34]"
            assert np.max(np.abs(samples)) > 0.1, f"{raga}-{emo}: audio is silent"
            assert swaras[0] == "Sa", f"{raga}-{emo}: first swara {swaras[0]} != Sa"
            assert swaras[-1] == "Sa", f"{raga}-{emo}: last swara {swaras[-1]} != Sa"

            for s in swaras:
                assert get_base_swara(s) in all_b, f"{raga}-{emo}: swara {s} not in raga swaras"

            for i in range(len(swaras) - 1):
                s1, s2 = swaras[i], swaras[i+1]
                r1, r2 = swara_to_ratio(s1), swara_to_ratio(s2)
                b2 = get_base_swara(s2)
                if r2 > r1:
                    assert b2 in aaroh_b, f"{raga}-{emo}: upward move {s1}->{s2} ({b2}) not in aaroh"
                elif r2 < r1:
                    assert b2 in avaroh_b, f"{raga}-{emo}: downward move {s1}->{s2} ({b2}) not in avaroh"

@pytest.mark.skipif(not USE_GENERATED, reason="Tune engine tests only run when USE_GENERATED is True")
def test_tune_determinism_and_distinct_emotions():
    """Verify same inputs give identical samples, and different emotions give different samples."""
    s1, _, _ = generate_tune("yaman", "peaceful", "seed_abc")
    s2, _, _ = generate_tune("yaman", "peaceful", "seed_abc")
    assert np.array_equal(s1, s2), "Deterministic generation failed for same inputs"

    s3, _, _ = generate_tune("yaman", "romantic", "seed_abc")
    assert not np.array_equal(s1, s3), "Different emotions must give different samples"

@pytest.mark.skipif(not USE_GENERATED, reason="Tune engine tests only run when USE_GENERATED is True")
def test_phrase_based_tunes_signature_phrases():
    """
    Verify phrase-based tunes for Yaman and Malkauns:
    1. Start and end on Sa.
    2. The vadi phrase appears at least 3 times.
    3. Same inputs give identical samples.
    4. Different emotions give different samples.
    """
    notes_db = load_raga_notes()
    ragas_to_test = ["yaman", "malkauns"]
    vadi_phrases = {
        "yaman": ".Ni Re Ga Re Sa",
        "malkauns": "Ma dha ni dha Ma",
    }

    for raga in ragas_to_test:
        emotions = SUPPORTED_RAGAS[raga]
        for emo in emotions:
            res = generate_tune(raga, emo, f"seed_{raga}_{emo}")
            samples, sr, swaras = res
            phrase_order = getattr(res, "phrase_order", None)

            assert swaras[0] == "Sa", f"{raga}-{emo} must start on Sa"
            assert swaras[-1] == "Sa", f"{raga}-{emo} must end on Sa"
            assert phrase_order is not None, f"{raga}-{emo} must have phrase_order"

            v_phrase = vadi_phrases[raga]
            count = sum(1 for p in phrase_order if p == v_phrase)
            assert count >= 3, f"{raga}-{emo}: vadi phrase '{v_phrase}' appeared {count} times, expected >= 3"

            # Same inputs give identical samples
            res_repeat = generate_tune(raga, emo, f"seed_{raga}_{emo}")
            assert np.array_equal(samples, res_repeat[0]), f"{raga}-{emo}: determinism check failed"

        # Different emotions give different samples
        if len(emotions) >= 2:
            res_emo1 = generate_tune(raga, emotions[0], "same_seed")
            res_emo2 = generate_tune(raga, emotions[1], "same_seed")
            assert not np.array_equal(res_emo1[0], res_emo2[0]), f"{raga}: different emotions must produce different samples"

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

def test_shree_does_not_match_inside_puriya_dhanashree():
    """Verify 'shree' does not match inside other names like puriya dhanashree."""
    raga_pd, is_supp_pd, _ = detect_raga_in_text("play puriya dhanashree please")
    assert raga_pd == "puriya_dhanashree"
    assert is_supp_pd is True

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
    """Verify deterministic retrieval given the same prompt."""
    prompts = [
        "I am stressed, play raga Yaman to feel calm",
        "make me energetic using Shankara",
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

def test_small_ragas_use_all_clips():
    """Verify a raga with fewer than 3 clips uses all its clips without index slicing failure."""
    res_malkauns_ser = retrieve_clip(raga="malkauns", target_emotion="serious", seed="test_seed_1")
    assert res_malkauns_ser["success"] is True
    assert res_malkauns_ser["clip"]["raga"] == "malkauns"

    res_malkauns_dev = retrieve_clip(raga="malkauns", target_emotion="devotional", seed="test_seed_2")
    assert res_malkauns_dev["success"] is True
    assert res_malkauns_dev["clip"]["raga"] == "malkauns"
