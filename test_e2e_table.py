"""
test_e2e_table.py - End-to-end tests printing prompt -> raga, target emotion, played or not, clip file, message.
"""

from main import generate_clip, PromptRequest

PROMPTS = [
    # Yaman
    "I am stressed, play raga Yaman to feel calm",
    "Feeling longing and love, play raga Yaman for romance",
    "In a spiritual mood, play raga Yaman for devotion",

    # Bhupali
    "I am cheerful, play Bhoop for happy mood",
    "Feeling restless and tired, play Bhoopali to feel peaceful",

    # Bhairav
    "Early morning prayer, play raga Bhairav for devotion",
    "Deep contemplation, play raga Bhairav for serious mood",
    "Feeling anxious, play raga Bhairav to feel calm and peaceful",

    # Madhuvanti
    "Deep affection in heart, play Madhuvanti for romance",
    "I am heartbroken and crying, play Madhuvanti to express my sadness",

    # Shudh Sarang
    "Feeling glad and joyous, play Shudh Sarang for happy atmosphere",
    "Carefree afternoon, play Shudh Sarang for light playful music",
    "Need high energy to work out, play Shudh Sarang for energetic motivation",

    # Mismatch & Unsupported
    "I am sad, make me happy using Madhuvanti",
    "play Bhairavi to feel peaceful",
    "Play raga Yaman to feel sad",
]

def run_e2e():
    print("=" * 140)
    header = f"{'Prompt':<48} | {'Raga':<13} | {'Target Emotion':<15} | {'Played?':<8} | {'Clip File':<24} | {'Message':<26}"
    print(header)
    print("=" * 140)

    for p in PROMPTS:
        req = PromptRequest(prompt=p)
        res = generate_clip(req)

        raga = str(res.get("raga_display") or res.get("detected_raga") or "-")
        target = str(res.get("target_emotion") or "-")
        played = "Yes" if res.get("success") else "No"
        clip = str(res.get("clip_file") or "-")
        if clip != "-":
            clip = clip.replace("dataset_clips/", "")
        msg = str(res.get("message") or "-")

        p_disp = (p[:45] + "...") if len(p) > 48 else p
        msg_disp = (msg[:23] + "...") if len(msg) > 26 else msg
        print(f"{p_disp:<48} | {raga:<13} | {target:<15} | {played:<8} | {clip:<24} | {msg_disp:<26}")

    print("=" * 140)

if __name__ == "__main__":
    run_e2e()
