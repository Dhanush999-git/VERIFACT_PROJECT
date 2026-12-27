from fastapi import FastAPI, UploadFile, File, HTTPException
import os
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
import os
import tempfile
from pathlib import Path

from fastapi import File, HTTPException, UploadFile
from pyzbar.pyzbar import decode as decode_qr
from PIL import Image

from ml.services.url_verification_service import verify_url

from ml.services.video_verification_service import verify_video
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# ============================================================
# PYTHON PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, BASE_DIR)


# ============================================================
# IMPORT MODELS
# ============================================================

from models.image_detector import ImageDetector
from models.text.text_detector import TextDetector


# ============================================================
# IMPORT VERIFICATION SERVICES
# ============================================================

from services.factcheck_service import FactCheckService
from services.web_evidence_service import WebEvidenceService
from services.evidence_nli_pipeline import EvidenceNLIPipeline
from services.verdict_engine import VerdictEngine


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="VeriFact ML API",
    version="1.0.0"
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:8081",
        "http://127.0.0.1:8081",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5000",
        "http://127.0.0.1:5000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST MODELS
# ============================================================

class TextPredictionRequest(BaseModel):

    text: str


class TextVerificationRequest(BaseModel):

    text: str


class URLVerificationRequest(BaseModel):

    url: str


# ============================================================
# LOAD MODELS AND SERVICES
# ============================================================

print("Loading VeriFact Image Detector...")

detector = ImageDetector()


print("Loading VeriFact Text Detector...")

text_detector = TextDetector()


print("Loading Fact Check Service...")

factcheck_service = FactCheckService()


print("Loading Web Evidence Service...")

web_evidence_service = WebEvidenceService()


print("Loading Evidence + NLI Pipeline...")

evidence_nli_pipeline = EvidenceNLIPipeline()


print("Loading Verdict Engine...")

verdict_engine = VerdictEngine()

from services.multi_claim_verifier import MultiClaimVerifier

print("Loading Multi-Claim Verifier...")

multi_claim_verifier = MultiClaimVerifier(
    factcheck_service=factcheck_service,
    web_evidence_service=web_evidence_service,
    evidence_nli_pipeline=evidence_nli_pipeline,
    verdict_engine=verdict_engine,
    text_detector=text_detector,
)

print("VeriFact ML API is ready.")


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "status": "online",
        "service": "VeriFact ML API",
        "models": {
            "image": "prithivMLmods/deepfake-detector-model-v1",
            "text": "GhostFaith/distilbert-fakenews"
        }
    }


# ============================================================
# HEALTH ENDPOINT
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "models": {
            "image": detector is not None,
            "text": text_detector is not None
        }
    }


# ============================================================
# IMAGE PREDICTION
# ============================================================

@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # VALIDATE IMAGE TYPE
    # --------------------------------------------------------

    allowed_types = {
        "image/jpeg",
        "image/jpg",
        "image/pjpeg",
        "image/png",
        "image/x-png",
        "image/webp",
        "application/octet-stream",
    }
    allowed_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    suffix = os.path.splitext(file.filename or "")[1].lower()

    if suffix not in allowed_extensions:
        if file.content_type in {"image/jpeg", "image/jpg", "image/pjpeg"}:
            suffix = ".jpg"
        elif file.content_type in {"image/png", "image/x-png"}:
            suffix = ".png"
        elif file.content_type == "image/webp":
            suffix = ".webp"
        else:
            raise HTTPException(
                status_code=400,
                detail="Only JPG, PNG and WebP images are supported."
            )

    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WebP images are supported."
        )


    # --------------------------------------------------------
    # READ UPLOADED FILE
    # --------------------------------------------------------

    contents = await file.read()

    if not contents:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )


    temporary_path = None


    try:

        # ----------------------------------------------------
        # CREATE TEMPORARY IMAGE FILE
        # ----------------------------------------------------

        suffix = os.path.splitext(
            file.filename or ".jpg"
        )[1]


        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(contents)

            temporary_path = temp_file.name


        # ----------------------------------------------------
        # RUN IMAGE DETECTOR
        # ----------------------------------------------------

        result = detector.predict(
            temporary_path
        )


        # ----------------------------------------------------
        # RETURN RESULT
        # ----------------------------------------------------

        return {
            "success": True,
            "filename": file.filename,
            "result": result
        }


    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Image prediction failed: {e}"
        )


    finally:

        # ----------------------------------------------------
        # DELETE TEMPORARY FILE
        # ----------------------------------------------------

        if (
            temporary_path
            and os.path.exists(temporary_path)
        ):

            os.remove(
                temporary_path
            ) 


# ============================================================
# STAGE 1: TEXT AI FAKE NEWS CLASSIFICATION (DistilBERT)
# ============================================================

@app.post("/verify/text/classify")
@app.post("/predict/text")
async def predict_text(
    request: TextPredictionRequest
):
    """
    STAGE 1: DistilBERT Fake News Detection (GhostFaith/distilbert-fakenews)
    Executes first and immediately returns model classification.
    """
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    try:
        model_res = multi_claim_verifier.classify_text(text)

        return {
            "success": True,
            "model_result": model_res,
            "result": model_res,
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Text classification failed: {e}"
        )


# ============================================================
# STAGE 2 - 6: EVIDENCE-BASED FACT CHECKING
# ============================================================

@app.post("/verify/text/factcheck")
async def verify_text_factcheck(
    request: TextVerificationRequest
):
    """
    STAGE 2 - STAGE 6: Evidence-based fact-checking pipeline.
    Runs claim extraction, Google News RSS search, evidence extraction/ranking,
    ModernBERT NLI evaluation, and verdict engine.
    """
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    if len(text) > 10000:
        raise HTTPException(
            status_code=413,
            detail="Text is too long. Maximum length is 10000 characters."
        )

    try:
        factcheck_res = multi_claim_verifier.verify_factcheck(text)

        return {
            "success": True,
            "fact_check_result": factcheck_res,
            "result": factcheck_res,
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Fact-check verification failed: {e}"
        )


# ============================================================
# COMPLETE UNIFIED TEXT VERIFICATION
# ============================================================

@app.post("/verify/text")
async def verify_text(
    request: TextVerificationRequest
):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    if len(text) > 10000:
        raise HTTPException(
            status_code=413,
            detail="Text is too long. Maximum length is 10000 characters."
        )

    try:
        verification_result = multi_claim_verifier.verify(text)

        return {
            "success": True,
            "result": verification_result,
            "model_result": verification_result.get("model_result"),
            "fact_check_result": verification_result.get("fact_check_result"),
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Text verification failed: {e}"
        )

# ============================================================
# VIDEO PREDICTION
# ============================================================

@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    """
    Verify a video using the local VideoMAE pipeline.

    Flow:
    Upload → temporary file → VideoMAE verification → result → cleanup
    """

    allowed_extensions = {
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".webm",
        ".mpeg",
        ".mpg",
    }

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided"
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Unsupported video format: {extension}",
                "allowed_formats": sorted(allowed_extensions)
            }
        )

    temp_path = None

    try:
        # --------------------------------------------------------
        # CREATE TEMPORARY VIDEO FILE
        # --------------------------------------------------------

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            temp_path = temp_file.name

            content = await file.read()

            # ----------------------------------------------------
            # VALIDATE FILE
            # ----------------------------------------------------

            if not content:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded video is empty"
                )

            # Maximum upload size: 500 MB
            max_size = 500 * 1024 * 1024

            if len(content) > max_size:
                raise HTTPException(
                    status_code=413,
                    detail="Video file is too large. Maximum size is 500 MB."
                )

            temp_file.write(content)

        print(
            f"Video received: {file.filename} "
            f"({len(content) / (1024 * 1024):.2f} MB)"
        )

        print(f"Temporary video: {temp_path}")

        # --------------------------------------------------------
        # RUN LOCAL VIDEOMAE DETECTOR
        # --------------------------------------------------------

        result = verify_video(temp_path)

        # --------------------------------------------------------
        # ADD FILE INFORMATION
        # --------------------------------------------------------

        if isinstance(result, dict):
            result["success"] = True
            result["filename"] = file.filename

        return result

    except HTTPException:
        raise

    except Exception as exc:
        print(f"Video verification error: {exc}")

        raise HTTPException(
            status_code=500,
            detail=f"Video verification failed: {exc}"
        )

    finally:
        # --------------------------------------------------------
        # CLEANUP TEMPORARY FILE
        # --------------------------------------------------------

        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
                print(f"Temporary video deleted: {temp_path}")
            except Exception as cleanup_error:
                print(
                    f"Could not delete temporary video: "
                    f"{cleanup_error}"
                )

                
@app.post("/predict/audio")
async def predict_audio(file: UploadFile = File(...)):
    allowed_types = {
        "audio/wav",
        "audio/wave",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp3",
        "audio/mp4",
        "audio/x-m4a",
        "audio/aac",
        "audio/flac",
        "audio/ogg",
        "audio/webm",
        "application/octet-stream",
    }

    filename = file.filename or "audio.wav"
    suffix = Path(filename).suffix.lower()

    allowed_extensions = {
        ".wav", ".mp3", ".m4a", ".mp4",
        ".aac", ".flac", ".ogg", ".webm",
    }

    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio file extension.",
        )

    ct = (file.content_type or "").split(";")[0].strip().lower()
    if ct and ct not in allowed_types and suffix not in allowed_extensions:
        raise HTTPException(
            status_code=415,
            detail="Unsupported audio content type.",
        )

    temp_path = None

    try:
        # Limit uploads to 25 MB.
        content = await file.read(25 * 1024 * 1024 + 1)

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Audio file exceeds the 25 MB limit.",
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        from ml.services.audio_verification_service import verify_audio

        result = verify_audio(temp_path)
        return result

    except HTTPException:
        raise

    except Exception as exc:
        print(f"Audio verification failed: {type(exc).__name__}: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Audio verification failed. Check the ML API terminal.",
        ) from exc

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()

                # ============================================================
# URL VERIFICATION
# ============================================================

@app.post("/verify/url")
async def verify_url_endpoint(request: URLVerificationRequest):
    try:
        result = verify_url(request.url)
        return result

    except Exception as exc:
        print(f"URL verification error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="URL verification failed."
        )


# ============================================================
# QR CODE VERIFICATION
# ============================================================

@app.post("/verify/qr")
async def verify_qr_endpoint(file: UploadFile = File(...)):
    import io

    allowed_types = {"image/png", "image/jpeg", "image/webp"}

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image type. Upload PNG, JPEG, or WEBP."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(image_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 5 MB size limit."
        )

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        decoded_text = ""
        try:
            decoded_codes = decode_qr(image)
            if decoded_codes:
                decoded_text = decoded_codes[0].data.decode("utf-8", errors="replace").strip()
        except Exception:
            pass

        # Fallback to OpenCV QRCodeDetector if pyzbar did not detect
        if not decoded_text:
            try:
                import cv2
                import numpy as np
                cv_img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                detector = cv2.QRCodeDetector()
                text, points, _ = detector.detectAndDecode(cv_img)
                if text:
                    decoded_text = text.strip()
            except Exception:
                pass

        if not decoded_text:
            raise HTTPException(
                status_code=422,
                detail="No readable QR code was detected."
            )

        from urllib.parse import urlparse
        import re

        # Check if decoded text is or contains an HTTP/HTTPS URL
        url_to_verify = None
        parsed = urlparse(decoded_text)
        if parsed.scheme.lower() in {"http", "https"} and parsed.hostname:
            url_to_verify = decoded_text
        else:
            url_match = re.search(r"https?://[^\s\"'<>]+", decoded_text)
            if url_match:
                url_to_verify = url_match.group(0).rstrip(".,;)")

        if url_to_verify:
            result = verify_url(url_to_verify)
            return {
                "success": True,
                "qr_detected": True,
                "decoded_content": decoded_text,
                "extracted_url": url_to_verify,
                "content_type": "url",
                "url_analysis": result,
            }

        # Check for UPI payment scheme
        if decoded_text.lower().startswith("upi://pay") or ("pa=" in decoded_text and "pn=" in decoded_text):
            is_fraud = any(k in decoded_text.lower() for k in ["refund", "cashback", "prize", "reward", "lottery", "support"])
            return {
                "success": True,
                "qr_detected": True,
                "decoded_content": decoded_text,
                "content_type": "upi",
                "verdict": "MALICIOUS" if is_fraud else "LEGITIMATE",
                "message": ("UPI Payment Fraud Trap Detected" if is_fraud else "Standard UPI Payment QR"),
            }

        return {
            "success": True,
            "qr_detected": True,
            "decoded_content": decoded_text,
            "content_type": "text",
            "verdict": "LEGITIMATE",
            "message": "QR text content decoded successfully."
        }

    except HTTPException:
        raise
    except Exception as exc:
        print(f"QR verification error: {exc}")
        raise HTTPException(
            status_code=500,
            detail="QR verification failed."
        )

    finally:
        await file.close()