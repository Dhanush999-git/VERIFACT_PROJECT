import requests

API_URL = "http://127.0.0.1:8000/predict/video"
VIDEO_PATH = "tests/video/samples/test_video.mp4"


def test_video_api():
    with open(VIDEO_PATH, "rb") as video:
        response = requests.post(
            API_URL,
            files={
                "file": (
                    "test_video.mp4",
                    video,
                    "video/mp4"
                )
            },
            timeout=300,
        )

    print("HTTP:", response.status_code)
    print(response.text)

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert "video" in data
    assert "verification" in data
    assert "model" in data

    verification = data["verification"]

    assert "is_authentic" in verification
    assert "confidence" in verification
    assert "real_probability" in verification
    assert "fake_probability" in verification
    assert "frames_analyzed" in verification

    print("\nVIDEO API TEST: PASSED")


if __name__ == "__main__":
    test_video_api()