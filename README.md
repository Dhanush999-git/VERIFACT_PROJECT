# VeriFact — Multi-Modal AI-Powered Content Authenticity Verification System

VeriFact is a unified AI-powered digital forensic platform designed to detect fake news, manipulated images, deepfake videos, AI-generated voices, phishing websites, and malicious QR codes.

The system combines deep learning models, digital forensic techniques, natural language processing, and evidence-based fact-checking to provide authenticity verdicts, confidence scores, forensic visualizations, and downloadable analysis reports.

---

## 📂 Project Architecture

The system follows a modular architecture consisting of a React frontend, Node.js backend, Python-based AI inference services, and MongoDB database.

```text
veri-truth-guardian/
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── contexts/
│   │   ├── hooks/
│   │   ├── lib/
│   │   └── pages/
│   ├── public/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   └── .env
│
├── backend/
│   ├── server.js
│   ├── package.json
│   └── .env
│
├── AI Inference Service (FastAPI)
│   ├── Text Verification
│   ├── Image Verification
│   ├── Video Verification
│   └── Audio Verification
│
├── package.json
└── README.md
```

---

## 🚀 Key Features

- Multi-modal content authenticity verification.
- Dedicated deep learning models for content classification.
- Real-time evidence-based fact-checking.
- Advanced digital forensic analysis.
- Deepfake image, video, and audio detection.
- Phishing website and malicious QR code detection.
- Real, Fake, and Uncertain classification.
- Confidence scores and forensic visualizations.
- Secure user authentication and authorization.
- Personalized dashboard and verification history.
- Downloadable PDF forensic reports.
- SHA-256 file integrity verification.
- Integrated Truth Assistant.

---

## 🛠 Verification Modules

### 1. 📄 Text Verification

Detects fake news, misleading claims, and potentially unreliable textual information using natural language processing and evidence-based verification.

- DistilBERT-based fake news classification.
- ModernBERT Large with FEVER-based Natural Language Inference.
- Google News RSS evidence retrieval.
- Claim and evidence comparison.
- Entailment, contradiction, and neutral classification.
- Authenticity verdict and confidence score.

### 2. 🖼 Image Verification

Identifies potentially AI-generated, manipulated, and digitally altered images using deep learning and forensic signal analysis.

- SigLIP Vision Transformer (ViT).
- Fast Fourier Transform (FFT) spectral analysis.
- Photo Response Non-Uniformity (PRNU) analysis.
- EXIF and metadata inspection.
- Compression artifact analysis.
- Patch and edge consistency analysis.
- Forensic visualizations and confidence scoring.

### 3. 🎥 Video Verification

Analyzes video content to identify potential deepfake generation and manipulation.

- VideoMAE deep learning model.
- Video frame extraction and preprocessing.
- Temporal feature analysis.
- Frame-level manipulation detection.
- Deepfake probability estimation.
- Video authenticity classification.

### 4. 🎙 Audio Verification

Detects AI-generated speech, synthetic audio, and potentially cloned voices.

- Wav2Vec2-based audio classification.
- Audio waveform preprocessing.
- Speech feature extraction.
- Acoustic pattern analysis.
- Synthetic voice probability estimation.
- Audio authenticity verdict.

### 5. 🌐 URL and Website Verification

Analyzes suspicious websites and URLs to identify potential phishing attacks and deceptive web content.

- URL structure analysis.
- Suspicious keyword detection.
- Domain and hostname inspection.
- HTTPS and protocol validation.
- Phishing risk assessment.
- Server-Side Request Forgery (SSRF) protection.
- Website safety classification.

### 6. 📱 QR Code Verification

Scans and analyzes QR codes to detect suspicious embedded content and malicious destinations.

- QR code decoding using jsQR.
- Embedded URL and text extraction.
- Suspicious destination analysis.
- Integration with URL verification.
- Phishing and security risk assessment.
- QR code safety verdict.

---

## 🧠 AI Models

| Verification Module | AI Model / Technique |
|---|---|
| Text Classification | DistilBERT |
| Evidence-Based Fact-Checking | ModernBERT Large — FEVER NLI |
| Image Verification | SigLIP ViT |
| Video Verification | VideoMAE |
| Audio Verification | Wav2Vec2 |
| URL Verification | Rule-Based Phishing Heuristics |
| QR Code Verification | jsQR and URL Analysis |

---

## ⚙️ System Workflow

```text
User Registration / Login
            ↓
     Verification Dashboard
            ↓
      Select Content Type
            ↓
    Upload File / Enter Input
            ↓
      Input Validation
            ↓
     Node.js + Express API
            ↓
   Content-Specific Processing
            ↓
 ┌──────────────────────────────┐
 │ AI Model Inference           │
 │ Digital Forensic Analysis    │
 │ Evidence-Based Fact-Checking │
 │ Security Risk Assessment     │
 └──────────────────────────────┘
            ↓
      Result Processing
            ↓
   Authenticity Classification
            ↓
    Real / Fake / Uncertain
            ↓
 Confidence Score & Visualization
            ↓
    MongoDB Verification History
            ↓
    Downloadable PDF Report
```

### Workflow Explanation

1. **User Authentication:** Users register or log in securely using JWT-based authentication.

2. **Content Submission:** Users select a verification module and upload a file or enter text, URLs, or QR codes.

3. **Input Validation:** The system validates the submitted content and applies appropriate security checks.

4. **Request Processing:** The Express backend routes the request to the corresponding verification service.

5. **AI Inference:** Dedicated deep learning models analyze text, images, videos, and audio through Python-based FastAPI services.

6. **Forensic Analysis:** Content-specific forensic techniques extract additional authenticity indicators.

7. **Evidence Verification:** Textual claims are compared against retrieved news evidence using Natural Language Inference.

8. **Result Generation:** The system processes the available analysis signals and generates an authenticity verdict with a confidence score.

9. **Result Visualization:** Users receive detailed analysis results, forensic indicators, and supporting evidence.

10. **History and Reporting:** Verification results are stored in MongoDB and can be exported as PDF forensic reports.

---

## 💻 Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React 18, TypeScript, Vite, Tailwind CSS |
| Backend | Node.js, Express.js 5 |
| AI Inference | Python, FastAPI |
| Database | MongoDB |
| Machine Learning | PyTorch, Hugging Face Transformers |
| AI Models | DistilBERT, ModernBERT, SigLIP ViT, VideoMAE, Wav2Vec2 |
| Forensic Analysis | FFT, PRNU, EXIF, Compression Analysis, SHA-256 |
| Authentication | JWT, bcrypt |
| Evidence Retrieval | Google News RSS |
| QR Code Processing | jsQR |
| PDF Generation | jsPDF |
| Hardware Acceleration | NVIDIA CUDA |

---

## 🚀 Quick Start Guide

### Prerequisites

- Node.js and npm
- Python
- MongoDB Community Server
- MongoDB Compass (optional database management interface)
- Git
- CUDA-compatible GPU (optional for accelerated inference)

### 1. Start MongoDB

Ensure the MongoDB database server is running and configure the backend connection for the `verifact` database.

### 2. Start the Backend API Server

```bash
cd backend
npm install
npm start
```

The backend API server runs on port `5000`.

### 3. Start the AI Inference Service

Navigate to the Python AI service directory, install its required dependencies, and start the FastAPI application using Uvicorn.

Ensure that the backend is configured with the correct AI service endpoint.

### 4. Start the Frontend Application

Open a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local development address displayed in the terminal, typically using port `8080` or `5173`.

---

## 🔐 Security Features

- JWT-based authentication.
- bcrypt password hashing.
- Protected API routes.
- Input and file validation.
- SSRF protection.
- SHA-256 file integrity hashing.
- User-specific verification history.
- Environment-based configuration management.

---

## 📊 Verification Results

The platform provides the following analysis outputs, depending on the selected verification module:

- Authenticity verdict: Real, Fake, or Uncertain.
- AI model confidence score.
- Forensic analysis indicators.
- Supporting evidence and explanations.
- Graphical visualizations.
- Content integrity information.
- Downloadable PDF forensic report.

---

## 👥 Target Users

- Journalists and fact-checkers.
- Cybersecurity professionals.
- Digital forensic investigators.
- Educational institutions.
- Researchers and students.
- Social media users.
- Organizations and businesses.
- General internet users.

---

## 📈 Future Enhancements

- Real-time social media content verification.
- Browser extension for instant authenticity checking.
- Multilingual fake news detection.
- Advanced document forgery detection.
- Improved deepfake detection models.
- Blockchain-based content provenance.
- Mobile application development.
- Cloud deployment and scalable AI inference.
- Expanded evidence retrieval and fact-checking capabilities.

---

## 🎯 Project Objective

VeriFact aims to combat digital misinformation, synthetic media, and online deception by providing a centralized, intelligent, and evidence-driven content authenticity verification platform.

By combining artificial intelligence with digital forensic techniques, the system helps users make informed decisions about the reliability and authenticity of digital content.

---

## 📌 Project Status

- Six integrated verification modules.
- Dedicated AI model integration.
- Digital forensic analysis.
- Evidence-based fact-checking.
- Secure authentication.
- Dashboard and verification history.
- PDF forensic report generation.
- Functional testing completed.

---

**VeriFact — Verify Content. Detect Manipulation. Build Digital Trust.**
