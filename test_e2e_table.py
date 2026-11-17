"""
test_e2e_table.py - Tests one prompt per raga and per emotion end to end and prints a table.
"""

from main import generate_clip, PromptRequest

TEST_PROMPTS = [
    # Yaman (peaceful, romantic, devotional)
    ("I am stressed, play raga Yaman to feel calm", "yaman", "peaceful"),
    ("Feeling longing and love, play raga Yaman for romance", "yaman", "romantic"),
    ("In a spiritual mood, play raga Yaman for devotion", "yaman", "devotional"),

    # Bhupali (happy, peaceful)
    ("I am cheerful, play Bhoop for happy mood", "bhupali", "happy"),
    ("Feeling restless and tired, play Bhoopali to feel peaceful", "bhupali", "peaceful"),

    # Bhairav (devotional, serious, peaceful)
    ("Early morning prayer, play raga Bhairav for devotion", "bhairav", "devotional"),
    ("Deep contemplation, play raga Bhairav for serious mood", "bhairav", "serious"),
    ("Feeling anxious, play raga Bhairav to feel calm and peaceful", "bhairav", "peaceful"),

    # Madhuvanti (romantic, sad)
    ("Deep affection in heart, play Madhuvanti for romance", "madhuvanti", "romantic"),
    ("I am heartbroken and crying, play Madhuvanti to express my sadness", "madhuvanti", "sad"),

    # Shudh Sarang (happy, light, energetic)
    ("Feeling glad and joyous, play Shudh Sarang for happy atmosphere", "shudh_sarang", "happy"),
    ("Carefree afternoon, play Shudh Sarang for light playful music", "shudh_sarang", "light"),
    ("Need high energy to work out, play Shudh Sarang for energetic motivation", "shudh_sarang", "energetic"),
]

def run_tests():
    print("=" * 125)
    header = f"{'Prompt':<52} | {'Raga':<13} | {'Start':<10} | {'Target':<11} | {'Clip File':<22} | {'Tempo':<6} | {'Group':<20}"
    print(header)
    print("=" * 125)

    results = []
    for prompt, expected_raga, expected_target in TEST_PROMPTS:
        req = PromptRequest(prompt=prompt)
        data = generate_clip(req)
        assert data["success"] is True, f"Failed for '{prompt}': {data['message']}"
        assert data["detected_raga"] == expected_raga, f"Expected {expected_raga}, got {data['detected_raga']}"
        assert data["target_emotion"] == expected_target, f"Expected {expected_target}, got {data['target_emotion']}"

        raga = data["detected_raga"]
        start = str(data["start_emotion"])
        target = data["target_emotion"]
        clip = data["clip_file"]
        tempo = str(data["tempo"])
        group = data["group"]

        results.append({
            "prompt": prompt,
            "raga": raga,
            "start": start,
            "target": target,
            "clip": clip,
            "tempo": tempo,
            "group": group
        })

        prompt_disp = (prompt[:49] + "...") if len(prompt) > 52 else prompt
        clip_disp = clip.replace("dataset_clips/", "")
        row = f"{prompt_disp:<52} | {raga:<13} | {start:<10} | {target:<11} | {clip_disp:<22} | {tempo:<6} | {group:<20}"
        print(row)

    print("=" * 125)
    return results

if __name__ == "__main__":
    run_tests()
