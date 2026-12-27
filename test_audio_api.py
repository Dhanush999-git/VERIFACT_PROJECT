import requests
from pathlib import Path

audio = Path("ml/tests/audio_samples/Recording_1(Ai).wav")

if not audio.is_file():
    raise FileNotFoundError(f"Audio file not found: {audio.resolve()}")

url = "http://127.0.0.1:8000/predict/audio"

print("Uploading:", audio.name)
print("Sending request to:", url)

with audio.open("rb") as f:
    response = requests.post(
        url,
        files={"file": (audio.name, f, "audio/wav")},
        timeout=300,
    )

print("HTTP status:", response.status_code)
print(response.text)
response.raise_for_status()
