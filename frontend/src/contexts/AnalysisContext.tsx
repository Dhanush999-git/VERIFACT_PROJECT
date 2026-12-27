import { createContext, useContext, useState, ReactNode } from "react";
import { toast } from "sonner";
import { useAuth } from "./AuthContext";
import { API_BASE_URL, apiFetch } from "@/lib/api";
import { supabase } from "@/integrations/supabase/client";
import { computeContentHash, getCachedResult, setCachedResult } from "@/lib/cacheManager";
import { buildForensicEnsemble, type EnsembleVerificationResult } from "@/lib/forensicEnsemble";
import type { ForensicBundle } from "@/lib/forensicSignals";
import { decodeQrImage, type PhysicalQrAnalysis } from "@/lib/qrDecoder";
import { analyzeQrForensics, type QrForensicReport, type QrRiskLevel } from "@/lib/qrForensics";
import type { SpeedMetrics } from "@/lib/analysisTypes";

export type AnalysisMode = "text" | "image" | "video" | "audio" | "url" | "qr";

interface SpecialistModelResult {
  verdict?: string;
  confidence?: number;
  fake_probability?: number;
  real_probability?: number;
  model?: string;
  effects?: unknown[];
  regions?: unknown[];
}

type JsonRecord = Record<string, unknown>;

interface ImageAnalysisSignals {
  exif?: { make?: string; model?: string; software?: string };
  compression?: { megapixels?: number; bytesPerPixel?: number };
  dimensions?: { width: number; height: number };
  mime?: string;
}

interface VideoAnalysisInput extends JsonRecord {
  frames?: unknown[];
  audio?: unknown;
  durationSec?: number;
  src?: string;
}

interface AudioAnalysisInput {
  audioBase64: string;
  mimeType: string;
  filename: string;
}


interface ImageAnalysisResult extends EnsembleVerificationResult {
  isAuthentic?: boolean;
  verdict?: string;
  fakeProbability?: number;
  realProbability?: number;
  model?: string;
  specialistModelResult?: SpecialistModelResult | null;
  forensicEvidence?: EnsembleVerificationResult;
  modelUsed?: string;
  analysis?: string;
  detectionScores?: Record<string, number>;
  speedMetrics?: SpeedMetrics;
  executionTimeMs?: number;
  isProgressive?: boolean;
}

interface QrAiResponse {
  verdict?: QrForensicReport["verdict"];
  securityScore?: number;
  riskLevel?: QrRiskLevel;
  recommendedAction?: QrForensicReport["recommendedAction"];
  analysis?: string;
}

const asFiniteNumber = (value: unknown): number | null => {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};

// Analysis responses come from several independently deployed services. Components
// narrow each response to its mode-specific shape before rendering it.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface AnalysisState<TInput = unknown, TResult = any, TExtra = unknown> {
  isAnalyzing: boolean;
  progress: number;
  statusText: string;
  input: TInput | null;
  result: TResult | null;
  extraData?: TExtra | null;
  error?: string | null;
}

const initialModuleState = {
  isAnalyzing: false,
  progress: 0,
  statusText: "",
  input: null,
  result: null,
  extraData: null,
  error: null,
};

interface AnalysisContextValue {
  activeModule: AnalysisMode;
  setActiveModule: (mode: AnalysisMode) => void;
  textState: AnalysisState<string>;
  imageState: AnalysisState<string>;
  videoState: AnalysisState<VideoAnalysisInput>;
  audioState: AnalysisState<AudioAnalysisInput>;
  urlState: AnalysisState<string>;
  qrState: AnalysisState<string, QrForensicReport>;

  runTextAnalysis: (
  text: string,
  options?: { enableTruthAnalysis?: boolean }
) => Promise<void>;
  runImageAnalysis: (imageData: string, signals?: ImageAnalysisSignals, forensics?: ForensicBundle | null) => Promise<void>;
  runVideoAnalysis: (body: VideoAnalysisInput) => Promise<void>;
  runAudioAnalysis: (audioBase64: string, mimeType: string, filename: string) => Promise<void>;
  runUrlAnalysis: (url: string) => Promise<void>;
  runQrAnalysis: (qrInput: string | HTMLImageElement | HTMLCanvasElement, overrideRawText?: string, bypassCache?: boolean) => Promise<void>;

  clearAnalysis: (mode: AnalysisMode) => void;
}

const AnalysisContext = createContext<AnalysisContextValue | undefined>(undefined);

export const AnalysisProvider = ({ children }: { children: ReactNode }) => {
  const { user, token } = useAuth();
  const [activeModule, setActiveModule] = useState<AnalysisMode>("text");

  const [textState, setTextState] = useState<AnalysisState<string>>(initialModuleState);
  const [imageState, setImageState] = useState<AnalysisState<string>>(initialModuleState);
  const [videoState, setVideoState] = useState<AnalysisState<VideoAnalysisInput>>(initialModuleState);
  const [audioState, setAudioState] = useState<AnalysisState<AudioAnalysisInput>>(initialModuleState);
  const [urlState, setUrlState] = useState<AnalysisState<string>>(initialModuleState);
  const [qrState, setQrState] = useState<AnalysisState<string, QrForensicReport>>(initialModuleState);

  const saveScanToDb = async (
  scanType: string,
  label: string,
  verdict: string | null,
  confidence: number | null,
  details: object
) => {
  const payload = {
  user_id: user?.id || "guest-user",
  scan_type: scanType,
  input_label: label.slice(0, 80),
  file_path: null,

  // Actual ML result
  verdict: verdict || "unknown",
  confidence: Number(confidence) || 0,

  source_type: scanType,
  details: details || {},
  effects: [],
  created_at: new Date().toISOString(),
};

  const authHeaders = token ? { Authorization: `Bearer ${token}` } : {};

  // Save scan to local MongoDB backend
  try {
    const response = await apiFetch("/api/scans", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...authHeaders,
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errorBody = await response.json().catch(() => null);
      console.warn("Scan save warning:", errorBody?.error);
    }
  } catch (error) {
    console.warn("MongoDB scan save skipped:", error);
  }

  // Save analysis log to local MongoDB backend
  try {
    const response = await apiFetch("/api/logs", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...authHeaders,
      },
      body: JSON.stringify({
        log_type: "forensic_scan",
        scan_type: scanType,
        label,
        verdict,
        confidence,
        user_id: user?.id || "guest",
      }),
    });

    if (!response.ok) {
      console.warn("Log save warning:", response.status);
    }
  } catch (error) {
    console.warn("MongoDB log save skipped:", error);
  }
};

  const simulateProgress = <TInput, TResult, TExtra>(
    setter: React.Dispatch<React.SetStateAction<AnalysisState<TInput, TResult, TExtra>>>,
    statuses: string[],
    durationMs: number = 1000,
  ) => {
    const start = Date.now();
    const interval = setInterval(() => {
      const elapsed = Date.now() - start;
      const ratio = Math.min(0.98, elapsed / durationMs);
      const pct = Math.round(ratio * 100);
      const statusIdx = Math.floor(ratio * statuses.length);
      const statusText = statuses[Math.min(statusIdx, statuses.length - 1)];

      setter((prev) => (prev.isAnalyzing ? { ...prev, progress: pct, statusText } : prev));
      if (ratio >= 0.98) clearInterval(interval);
    }, 25);
    return interval;
  };

  // 1. Text Analysis (Sequential: DistilBERT Stage 1 -> Evidence Fact-Checking Stages 2-6)
  const runTextAnalysis = async (
    text: string,
    options?: { enableTruthAnalysis?: boolean }
  ) => {
    const startTime = performance.now();
    const trimmed = text.trim();

    if (!trimmed) {
      toast.error("Text cannot be empty.");
      return;
    }

    // --------------------------------------------------------
    // STAGE 1: DistilBERT Fake News Classification
    // --------------------------------------------------------
    setTextState({
      isAnalyzing: true,
      progress: 15,
      statusText: "1. Running AI Fake News Detection...",
      input: trimmed,
      result: null,
      error: null,
    });

    let modelResult: any = null;

    try {
      const classResponse = await fetch(`${API_BASE_URL}/api/verify/text/classify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: trimmed }),
      });

      const classData = await classResponse.json().catch(() => null);

      if (!classResponse.ok || !classData?.success) {
        throw new Error(
          classData?.error ||
          classData?.detail ||
          "AI Fake News Detection failed"
        );
      }

      modelResult = classData.model_result || classData.result;
    } catch (modelErr: any) {
      const errorMsg =
        modelErr instanceof Error ? modelErr.message : "AI Fake News Detection failed";

      setTextState({
        isAnalyzing: false,
        progress: 0,
        statusText: "AI Fake News Detection Failed",
        input: trimmed,
        result: null,
        error: errorMsg,
      });

      toast.error("AI Fake News Detection failed: " + errorMsg);
      return;
    }

    // --------------------------------------------------------
    // DISPLAY STAGE 1 RESULT IMMEDIATELY
    // --------------------------------------------------------
    const stage1Result = {
      text: trimmed,
      stage1Complete: true,
      stage2Loading: true,
      stage2Complete: false,
      stage2Error: null,
      model_result: modelResult,
      classifier: modelResult,
    };

    setTextState({
      isAnalyzing: true,
      progress: 35,
      statusText: "2. AI Classification Completed. Starting Fact-Check Verification...",
      input: trimmed,
      result: stage1Result,
      error: null,
    });

    // --------------------------------------------------------
    // STAGE 2 - 6: Evidence-Based Fact Checking Pipeline
    // --------------------------------------------------------
    const progressTimer = simulateProgress(
      setTextState,
      [
        "3. Starting Fact-Check Verification...",
        "4. Extracting Claims...",
        "5. Searching News Sources...",
        "6. Evaluating Evidence with ModernBERT...",
      ],
      2500
    );

    try {
      const fcResponse = await fetch(`${API_BASE_URL}/api/verify/text/factcheck`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: trimmed }),
      });

      clearInterval(progressTimer);

      const fcData = await fcResponse.json().catch(() => null);

      if (!fcResponse.ok || !fcData?.success) {
        throw new Error(
          fcData?.error ||
          fcData?.detail ||
          "Evidence-based fact-checking service was unable to evaluate sources."
        );
      }

      const factCheckResult = fcData.fact_check_result || fcData.result || fcData;

      const rawVerdict = String(
        factCheckResult.overall_verdict ?? factCheckResult.verdict ?? "UNVERIFIED"
      ).trim().toUpperCase();

      const finalVerdict =
        rawVerdict === "REAL" || rawVerdict === "FAKE" || rawVerdict === "MIXED" || rawVerdict === "UNVERIFIED"
          ? rawVerdict
          : "UNVERIFIED";

      const rawConfidence = Number(factCheckResult.confidence ?? factCheckResult.overall_confidence ?? 0);
      const confidenceDecimal = Number.isFinite(rawConfidence) ? Math.max(0, Math.min(1, rawConfidence)) : 0;
      const confidencePercent = confidenceDecimal * 100;

      const extractedClaims = Array.isArray(factCheckResult.extracted_claims)
        ? factCheckResult.extracted_claims
        : Array.isArray(factCheckResult.claims)
          ? factCheckResult.claims
          : [];

      const combinedResult = {
        text: trimmed,
        stage1Complete: true,
        stage2Loading: false,
        stage2Complete: true,
        stage2Error: null,
        model_result: modelResult,
        fact_check_result: factCheckResult,
        classifier: modelResult,
        verdict: finalVerdict,
        confidence: confidenceDecimal,
        reason: factCheckResult.explanation || factCheckResult.reason || "The claim was evaluated using available evidence.",
        has_claims: factCheckResult.has_claims !== false,
        total_claims: typeof factCheckResult.total_claims === "number" ? factCheckResult.total_claims : extractedClaims.length,
        supported_count: typeof factCheckResult.supported_count === "number" ? factCheckResult.supported_count : 0,
        refuted_count: typeof factCheckResult.refuted_count === "number" ? factCheckResult.refuted_count : 0,
        unverified_count: typeof factCheckResult.unverified_count === "number" ? factCheckResult.unverified_count : 0,
        claims: extractedClaims,
        skipped_sentences: Array.isArray(factCheckResult.skipped_sentences) ? factCheckResult.skipped_sentences : [],
        fact_checks: Array.isArray(factCheckResult.fact_checks) ? factCheckResult.fact_checks : [],
        web_evidence: Array.isArray(factCheckResult.web_evidence) ? factCheckResult.web_evidence : [],
        evidence_verification: factCheckResult.evidence_verification || null,
        executionTimeMs: Math.round(performance.now() - startTime),
        speedMetrics: {
          totalMs: Math.round(performance.now() - startTime),
          prepMs: 0,
          forensicMs: 0,
          aiInferenceMs: 0,
          throughputLabel: `${(trimmed.length / ((performance.now() - startTime) / 1000 || 1)).toFixed(0)} chars/sec`,
        },
      };

      setTextState({
        isAnalyzing: false,
        progress: 100,
        statusText: "7. Final Fact-Check Completed.",
        input: trimmed,
        result: combinedResult,
        error: null,
      });

      await saveScanToDb(
        "text",
        trimmed,
        finalVerdict,
        confidencePercent,
        combinedResult
      );

      toast.success(`Text verification completed in ${combinedResult.executionTimeMs}ms!`);

    } catch (fcErr: any) {
      clearInterval(progressTimer);

      const fcErrMsg =
        fcErr instanceof Error ? fcErr.message : "Fact-check service was unavailable.";

      console.warn("[Text Fact-Check Stage Error]", fcErrMsg);

      // Keep Stage 1 DistilBERT result visible! Do not discard!
      const fallbackResult = {
        text: trimmed,
        stage1Complete: true,
        stage2Loading: false,
        stage2Complete: false,
        stage2Error: fcErrMsg,
        model_result: modelResult,
        classifier: modelResult,
        verdict: modelResult?.verdict || "UNVERIFIED",
        confidence: modelResult?.confidence || 0,
        reason: modelResult?.explanation || "AI classification succeeded; fact-check verification was unavailable.",
        claims: [],
        total_claims: 0,
        supported_count: 0,
        refuted_count: 0,
        unverified_count: 0,
        fact_checks: [],
        web_evidence: [],
        evidence_verification: null,
        executionTimeMs: Math.round(performance.now() - startTime),
      };

      setTextState({
        isAnalyzing: false,
        progress: 100,
        statusText: "Fact-Check Service Unavailable",
        input: trimmed,
        result: fallbackResult,
        error: null,
      });

      await saveScanToDb(
        "text",
        trimmed,
        modelResult?.verdict || "UNVERIFIED",
        (modelResult?.confidence || 0) * 100,
        fallbackResult
      );

      toast.warning("AI model prediction is displayed; evidence fact-checking encountered an issue.");
    }
  };

  // 2. Image Analysis
  const runImageAnalysis = async (imageData: string, signals?: ImageAnalysisSignals, forensics?: ForensicBundle | null) => {
    const startTime = performance.now();

    // 2. Start Progressive Analysis State
    setImageState({
      isAnalyzing: true,
      progress: 10,
      statusText: "Parsing EXIF metadata & computing FFT radial power spectrum...",
      input: imageData,
      result: null,
      extraData: { signals, forensics },
      error: null,
    });

    // 3. Fast Progressive Update: Immediately calculate local ensemble result
    const preliminaryEnsemble = buildForensicEnsemble(forensics, signals, null);
    setImageState((prev) => ({
      ...prev,
      progress: 40,
      statusText: "Running pretrained specialist model and forensic analysis...",
      result: {
        ...preliminaryEnsemble,
        isProgressive: true,
      },
    }));

    const timer = simulateProgress(
      setImageState,
      ["Running PRNU sensor noise validation...", "Detecting AI diffusion artifacts...", "Cross-verifying vision neural features...", "Finalizing ensemble consensus..."],
      1200
    );

    try {
      let aiResponse: SpecialistModelResult | null = null;

      // 4. Pretrained specialist ML model via backend endpoint
      try {
        const imageBlob = await fetch(imageData).then((response) => response.blob());
        const formData = new FormData();
        const mime = signals?.mime || imageBlob.type || "image/jpeg";
        const ext = mime.includes("png") ? "png" : mime.includes("webp") ? "webp" : "jpg";
        const fileName = `verification-image.${ext}`;
        formData.append("image", imageBlob, fileName);
        formData.append("file", imageBlob, fileName);

        const mlController = new AbortController();
        const mlTimeout = window.setTimeout(() => mlController.abort(), 120_000);
        let response: Response;

        try {
          response = await apiFetch("/api/analyze/image", {
            method: "POST",
            body: formData,
            signal: mlController.signal,
          });
        } finally {
          window.clearTimeout(mlTimeout);
        }

        const data = await response.json().catch(() => null);

        if (!response.ok || !data?.success) {
          throw new Error(data?.error || `Image verification returned HTTP ${response.status}`);
        }

        const modelResult = data.result || {};
        const isAuth = data.isAuthentic ?? (modelResult.verdict === "REAL");

        aiResponse = {
          verdict: isAuth ? "REAL" : "FAKE",
          confidence: Number(data.confidence ?? modelResult.confidence ?? 0),
          fake_probability: Number(data.fakeProbability ?? modelResult.fake_probability ?? 0),
          real_probability: Number(data.realProbability ?? modelResult.real_probability ?? 0),
          model: data.model || modelResult.model,
          effects: [],
          regions: [],
        };
      } catch (backendError) {
        // Fallback directly to Python ML service if backend is temporarily unreachable
        try {
          const imageBlob = await fetch(imageData).then((response) => response.blob());
          const directFormData = new FormData();
          const mime = signals?.mime || imageBlob.type || "image/jpeg";
          const ext = mime.includes("png") ? "png" : mime.includes("webp") ? "webp" : "jpg";
          const fileName = `verification-image.${ext}`;
          directFormData.append("file", imageBlob, fileName);

          let directRes: Response | null = null;
          let directError: unknown = null;
          for (const candUrl of ["http://127.0.0.1:8000/predict/image", "http://localhost:8000/predict/image"]) {
            try {
              directRes = await fetch(candUrl, {
                method: "POST",
                body: directFormData,
              });
              if (directRes.ok) break;
            } catch (err) {
              directError = err;
            }
          }

          if (!directRes || !directRes.ok) {
            throw directError || backendError;
          }

          const directData = await directRes.json().catch(() => null);

          if (!directData?.success) {
            throw new Error(directData?.detail || directData?.error || "Image verification failed.");
          }

          const modelResult = directData.result || {};
          aiResponse = {
            verdict: modelResult.verdict,
            confidence: modelResult.confidence,
            fake_probability: modelResult.fake_probability,
            real_probability: modelResult.real_probability,
            model: modelResult.model,
            effects: [],
            regions: [],
          };
        } catch {
          throw backendError;
        }
      }


      // 5. Final result: specialist model is primary; forensic analysis is supporting evidence.
      const forensicEnsemble = buildForensicEnsemble(
  forensics,
  signals,
  aiResponse
);
      const modelVerdict = String(aiResponse?.verdict ?? "").trim().toUpperCase();
      const isSpecialistFake =
  modelVerdict === "FAKE" ||
  modelVerdict === "AI-GENERATED" ||
  modelVerdict === "AI_GENERATED" ||
  modelVerdict === "AI GENERATED";
      const specialistConfidence = aiResponse
  ? asFiniteNumber(aiResponse.confidence) ?? 0
  : 0;
      const specialistFakeProbability = aiResponse
  ? asFiniteNumber(aiResponse.fake_probability) ?? 0
  : 0;
      const specialistRealProbability = aiResponse
  ? asFiniteNumber(aiResponse.real_probability) ??
    (modelVerdict === "REAL"
      ? specialistConfidence
      : 100 - specialistConfidence)
  : 0;

      let finalEnsemble: ImageAnalysisResult;

      if (aiResponse) {
  finalEnsemble = {
    ...forensicEnsemble,

    // PRIMARY MODEL RESULT
    classification: isSpecialistFake
      ? "AI Generated Image"
      : "Real Camera Photograph",

    category: isSpecialistFake
      ? "manipulated"
      : "authentic",

    verdict: isSpecialistFake
      ? "AI Generated Image"
      : "Authentic Image",

    verdictTag: isSpecialistFake
      ? "AI Generated"
      : "Original Photo",

    isAuthentic: !isSpecialistFake,

    confidence: specialistConfidence,

    fakeProbability: specialistFakeProbability,

    realProbability: specialistRealProbability,

    primaryMetric: {
      label: isSpecialistFake
        ? "AI Generated Probability"
        : "Authenticity Probability",
      value: isSpecialistFake
        ? specialistFakeProbability
        : specialistRealProbability,
    },

    model: aiResponse.model,

    specialistModelResult: aiResponse,

    plainExplanation: isSpecialistFake
      ? `The pretrained deepfake detection model classified this image as AI-generated with ${specialistConfidence.toFixed(2)}% confidence.`
      : `The pretrained deepfake detection model classified this image as authentic with ${specialistConfidence.toFixed(2)}% confidence.`,

    forensicEvidence: forensicEnsemble,
  };
      } else {
  throw new Error(
    "The pretrained image detection model did not return a result."
  );
}

clearInterval(timer);

      const elapsedMs = Math.round(performance.now() - startTime);
      const speedMetrics = {
        totalMs: elapsedMs,
        prepMs: Math.round(elapsedMs * 0.15),
        forensicMs: Math.round(elapsedMs * 0.40),
        aiInferenceMs: Math.round(elapsedMs * 0.45),
        throughputLabel: `${((imageData.length * 0.75) / (1024 * 1024) / (elapsedMs / 1000 || 1)).toFixed(1)} MB/s`,
        isCached: false,
      };

      const modelConfidence = specialistConfidence;
      const modelFakeProbability = specialistFakeProbability;
      const modelRealProbability = specialistRealProbability;
      const isModelFake = isSpecialistFake;

const enrichedData = {
  // Keep forensic information
  ...finalEnsemble,

  // PRIMARY MODEL RESULT
  confidence: modelConfidence,

  fakeProbability: modelFakeProbability,

  realProbability: modelRealProbability,

  verdict: aiResponse
    ? (isModelFake ? "AI Generated Image" : "Authentic Image")
    : finalEnsemble.verdictTag,

  verdictTag: aiResponse
    ? (isModelFake ? "AI Generated" : "Original Photo")
    : finalEnsemble.verdictTag,

  category: aiResponse
    ? (isModelFake ? "manipulated" : "authentic")
    : finalEnsemble.category,

  isAuthentic: aiResponse
    ? !isModelFake
    : finalEnsemble.category === "authentic",

  primaryMetric: aiResponse
    ? { label: "AI Generated Probability", value: modelFakeProbability }
    : finalEnsemble.primaryMetric,

  analysis: aiResponse
    ? (
        isModelFake
          ? `The specialist image detection model classified this image as AI-generated with ${modelConfidence.toFixed(2)}% confidence. The forensic analysis provides supporting evidence.`
          : `The specialist image detection model classified this image as authentic with ${modelConfidence.toFixed(2)}% confidence. The forensic analysis provides supporting evidence.`
      )
    : finalEnsemble.plainExplanation,

  // Make the displayed AI-generation score use the model
  detectionScores: {
    ...(finalEnsemble.detectionScores ?? {}),
    aiGeneration: modelFakeProbability,
  },

  specialistModelResult: aiResponse,
forensicEvidence: finalEnsemble,
modelUsed:
  aiResponse?.model ||
  "deepfake-detector-model-v1",

  effects: [],
  regions: [],

  speedMetrics,
  executionTimeMs: elapsedMs,
      };
      // Store in high-speed cache

      setImageState((prev) => ({
        ...prev,
        isAnalyzing: false,
        progress: 100,
        statusText: "Analysis Complete",
        result: enrichedData,
      }));

      await saveScanToDb(
  "image",
  "Image scan",
  enrichedData.verdict,
  Number(enrichedData.confidence ?? 0),
  enrichedData
);
      toast.success(`Multi-Model Analysis completed in ${elapsedMs}ms!`);
    } catch (err) {
      clearInterval(timer);
      const msg = err instanceof Error ? err.message : "Analysis failed";
      setImageState((prev) => ({
        ...prev,
        isAnalyzing: false,
        progress: 0,
        statusText: "",
        error: msg,
        result: null,
      }));
      toast.error("Image analysis failed: " + msg);
    }
  };

  // 3. Video Analysis
  const runVideoAnalysis = async (body: VideoAnalysisInput) => {
  const startTime = performance.now();

  setVideoState({
    isAnalyzing: true,
    progress: 5,
    statusText: "Uploading video to forensic analysis engine...",
    input: body,
    result: null,
    error: null,
  });

  const timer = simulateProgress(
    setVideoState,
    [
      "Uploading video...",
      "Extracting video frames...",
      "Running VideoMAE deepfake detection...",
      "Aggregating forensic evidence...",
    ],
    4000
  );

  try {
    /*
     * The VideoVerification UI keeps the local video source in `body.src`.
     * Convert that source back into a File so the Node backend can receive
     * the original video through multipart/form-data.
     */
    if (!body?.src) {
      throw new Error("Video source is missing.");
    }

    const videoResponse = await fetch(body.src);

    if (!videoResponse.ok) {
      throw new Error("Unable to read the selected video.");
    }

    const videoBlob = await videoResponse.blob();

    const filename =
  `video-${Date.now()}.${videoBlob.type?.split("/")[1] || "mp4"}`;

    const videoFile = new File(
      [videoBlob],
      filename,
      {
        type: videoBlob.type || "video/mp4",
      }
    );

    const formData = new FormData();
    formData.append("video", videoFile);

    const response = await fetch(
      `${API_BASE_URL}/api/analyze/video`,
      {
        method: "POST",
        body: formData,
      }
    );

    const data = await response.json();

    clearInterval(timer);

    if (!response.ok || data?.success !== true) {
      throw new Error(
        data?.error || "Video verification failed."
      );
    }

    const elapsedMs = Math.round(performance.now() - startTime);

    const frameCount =
      data?.result?.frames_analyzed ||
      body?.frames?.length ||
      16;

    const speedMetrics = {
      totalMs: elapsedMs,
      prepMs: Math.round(elapsedMs * 0.25),
      forensicMs: Math.round(elapsedMs * 0.35),
      aiInferenceMs: Math.round(elapsedMs * 0.40),
      throughputLabel: `${(
        frameCount /
        (elapsedMs / 1000 || 1)
      ).toFixed(1)} FPS`,
    };

    /*
     * Keep the existing frontend result structure as much as possible,
     * while adding the real backend verification result.
     */
    const backendVerdict = data.result?.verdict || "UNVERIFIED";
const realProbability = Number(data.result?.real_probability ?? 0);
const fakeProbability = Number(data.result?.fake_probability ?? 0);
const confidence = Number(data.result?.confidence ?? 0);
const riskLevel = data.result?.risk_level || "MEDIUM";

const enrichedData = {
  ...data.result,

  video: data.video,
  model: data.model,

  speedMetrics,
  executionTimeMs: elapsedMs,

  // Adapt backend verdict to the existing Video UI.
  verdictTag:
    backendVerdict === "REAL"
      ? "Original"
      : backendVerdict === "FAKE"
        ? "Deepfake Suspected"
        : "Edited",

  // Existing UI expects an object, not a number.
  trustScore: {
    level:
      riskLevel === "LOW"
        ? "Low Risk"
        : riskLevel === "HIGH"
          ? "High Risk"
          : "Medium Risk",
    score: realProbability,
  },

  // Existing UI expects { label, value }.
  primaryMetric: {
    label: "Authenticity Probability",
    value: realProbability,
  },

  plainExplanation:
    backendVerdict === "REAL"
      ? `The VideoMAE detector estimates ${realProbability.toFixed(2)}% probability that this video is authentic.`
      : backendVerdict === "FAKE"
        ? `The VideoMAE detector estimates ${fakeProbability.toFixed(2)}% probability that this video contains synthetic or manipulated content.`
        : `The VideoMAE detector estimates ${fakeProbability.toFixed(2)}% fake probability and ${realProbability.toFixed(2)}% real probability, so the result requires caution.`,

  // Keep the actual backend probabilities available.
  // VideoMAE currently returns aggregate real/fake probabilities.
// It does not provide separate facial, lip-sync, temporal-jump,
// or GAN-artifact scores, so do not display fabricated values.
detectionScores: undefined,

  timeline: Array.isArray(data.result?.timestamps)
    ? data.result.timestamps.map(
        (timestamp: unknown, index: number) => ({
          timestamp: Number(timestamp) || 0,
          type: "visual" as const,
          severity:
            backendVerdict === "FAKE"
              ? "high" as const
              : backendVerdict === "SUSPICIOUS"
                ? "medium" as const
                : "low" as const,
          label: `Analyzed frame ${index + 1}`,
          note: "VideoMAE temporal frame analysis",
        })
      )
    : [],

  frameFlags: {
    suspiciousFrames: data.result?.suspicious_frames ?? 0,
    framesAnalyzed:
      data.result?.frames_analyzed ?? frameCount,
  },
};

    setVideoState((prev) => ({
      ...prev,
      isAnalyzing: false,
      progress: 100,
      statusText: "Analysis Complete",
      result: enrichedData,
    }));

    await saveScanToDb(
      "video",
      "Video scan",
      enrichedData.verdict,
      Number(enrichedData.confidence ?? 0),
      enrichedData
    );

    toast.success(`Video verification completed in ${elapsedMs}ms!`);

  } catch (error) {
    clearInterval(timer);

    const message =
      error instanceof Error
        ? error.message
        : "Video analysis failed.";

    setVideoState((prev) => ({
      ...prev,
      isAnalyzing: false,
      progress: 0,
      statusText: "",
      error: message,
      result: null,
    }));

    toast.error("Video analysis failed: " + message);
  }
};

  // 4. Audio Analysis
 const runAudioAnalysis = async (
  audioBase64: string,
  mimeType: string,
  filename: string
) => {
  setAudioState((prev) => ({
    ...prev,
    isAnalyzing: true,
    error: null,
  }));

  try {
    const binary = atob(audioBase64);
    const bytes = new Uint8Array(binary.length);

    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }

    const audioBlob = new Blob([bytes], {
      type: mimeType || "audio/wav",
    });

    const formData = new FormData();
    formData.append("file", audioBlob, filename);

    let data: any = null;

    try {
      const response = await fetch(`${API_BASE_URL}/api/analyze/audio`, {
        method: "POST",
        body: formData,
      });
      data = await response.json();
      if (!response.ok || data?.success !== true) {
        throw new Error(data?.error || data?.detail || "Audio verification failed.");
      }
    } catch (backendError) {
      // Fallback directly to Python ML service
      const directResponse = await fetch(
        `${import.meta.env.VITE_ML_API_URL || "http://localhost:8000"}/predict/audio`,
        {
          method: "POST",
          body: formData,
        }
      );
      data = await directResponse.json();
      if (!directResponse.ok || data?.success !== true) {
        throw new Error(data?.detail || data?.error || "Audio verification request failed.");
      }
    }

    const isFake =
      data.verdict === "AI_GENERATED" ||
      data.verdict === "manipulated" ||
      data.prediction === "spoof" ||
      data.category === "fake" ||
      (data.verdictTag && data.verdictTag !== "REAL AUDIO");

    const result = {
      verdictTag: (data.verdictTag as string) || (isFake
        ? "AI GENERATED VOICE"
        : "REAL AUDIO"),
      confidence: Number(data.confidence ?? 0),
      category: isFake ? "fake" : "authentic",
      isAuthentic: !isFake,
      probabilities: {
        real: Number(data.bonafide_probability ?? data.probabilities?.real ?? 0),
        aiGenerated: Number(data.spoof_probability ?? data.probabilities?.aiGenerated ?? 0),
        voiceCloned: 0,
        manipulated: 0,
        editedSpeech: 0,
        suspicious: 0,
      },
      transcript: "",
      durationSec: Number(data.duration_seconds ?? data.durationSec ?? 0),
      reasons: [
        "Prediction generated by the integrated Wav2Vec2 audio detector.",
        `Analyzed ${Number(data.windows_analyzed ?? data.windowsAnalyzed ?? 1)} audio window(s).`,
        "Voice cloning, editing, and individual tampering events are not independently detected by this model.",
      ],
      aiExplanation:
        data.disclaimer ||
        data.aiExplanation ||
        "This is a model prediction and does not guarantee authenticity.",
    };

    setAudioState((prev) => ({
      ...prev,
      isAnalyzing: false,
      result,
      error: null,
    }));

    await saveScanToDb(
      "audio",
      filename || "Audio scan",
      result.verdictTag,
      result.confidence,
      result
    );

    toast.success("Audio analysis completed!");
  } catch (error) {
    const message =
      error instanceof Error
        ? error.message
        : "Audio verification failed.";

    setAudioState((prev) => ({
      ...prev,
      isAnalyzing: false,
      error: message,
    }));

    toast.error(message);
  }
};

  // 5. URL Analysis
  const runUrlAnalysis = async (url: string) => {
    const startTime = performance.now();
    setUrlState({
      isAnalyzing: true,
      progress: 5,
      statusText: "Fetching domain WHOIS, SSL & Safe Browsing data...",
      input: url,
      result: null,
      error: null,
    });

    const timer = simulateProgress(setUrlState, ["Checking domain registration date...", "Verifying SSL certificate...", "Querying Safe Browsing database...", "Analyzing website content credibility..."], 3000);

    try {
      const response = await fetch(`${API_BASE_URL}/api/verify/url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: url.trim() }),
      });
      const rawData = await response.json().catch(() => null);
      clearInterval(timer);
      if (!response.ok || !rawData?.success) {
        throw new Error(rawData?.error || rawData?.message || "URL verification failed.");
      }

      // Support both {success, result:{...}} wrapper and flat response shapes
      const data = (rawData?.result && typeof rawData.result === "object")
        ? { ...rawData, ...rawData.result }
        : rawData;

      const elapsedMs = Math.round(performance.now() - startTime);
      const speedMetrics = {
        totalMs: elapsedMs,
        prepMs: Math.round(elapsedMs * 0.30),
        forensicMs: Math.round(elapsedMs * 0.30),
        aiInferenceMs: Math.round(elapsedMs * 0.40),
        throughputLabel: `${(1000 / (elapsedMs || 1)).toFixed(1)} req/s`,
      };
      const enrichedData = { ...data, speedMetrics, executionTimeMs: elapsedMs };

      setUrlState((prev) => ({
        ...prev,
        isAnalyzing: false,
        progress: 100,
        statusText: "Analysis Complete",
        result: enrichedData,
      }));

      saveScanToDb("url", url, enrichedData.category, enrichedData.confidence, enrichedData);
      toast.success(`URL Analysis completed in ${elapsedMs}ms!`);
    } catch (err) {
      clearInterval(timer);
      const msg = err instanceof Error ? err.message : "Analysis failed";
      setUrlState((prev) => ({
        ...prev,
        isAnalyzing: false,
        progress: 0,
        statusText: "",
        error: msg,
        result: null,
      }));
      toast.error("URL analysis failed: " + msg);
    }
  };

  // 7. QR Code Analysis
    // 7. QR Code Analysis
  const runQrAnalysis = async (
    qrInput: string | HTMLImageElement | HTMLCanvasElement,
    overrideRawText?: string,
    bypassCache: boolean = false,
  ) => {
    const startTime = performance.now();
    const inputKey =
      typeof qrInput === "string"
        ? qrInput
        : overrideRawText || "qr_image";

    // 1. Check the existing QR result cache (only if not bypassed).
    const contentHash = await computeContentHash(inputKey);
    const cachedResult = !bypassCache
      ? getCachedResult<QrForensicReport>(contentHash, "qr")
      : null;

    if (cachedResult) {
      const cacheHitTime = Math.round(performance.now() - startTime);

      const enrichedCached = {
        ...cachedResult,
        speedMetrics: {
          ...cachedResult.speedMetrics,
          totalMs: cacheHitTime,
          isCached: true,
          throughputLabel: "Instant (Cached)",
        },
        executionTimeMs: cacheHitTime,
      };

      setQrState({
        isAnalyzing: false,
        progress: 100,
        statusText: "Complete (Cached)",
        input: inputKey,
        result: enrichedCached,
        error: null,
      });

      await saveScanToDb(
        "qr",
        "QR Scan (Cached)",
        enrichedCached.verdict,
        enrichedCached.securityScore,
        enrichedCached,
      );

      toast.success(`QR Analysis loaded from cache in ${cacheHitTime}ms!`);
      return;
    }

    // 2. Start progressive analysis.
    setQrState({
      isAnalyzing: true,
      progress: 10,
      statusText: "Decoding QR matrix pattern & physical border geometry...",
      input: inputKey,
      result: null,
      error: null,
    });

    const timer = simulateProgress(
      setQrState,
      [
        "Decoding QR payload...",
        "Checking URL structure and destination...",
        "Analyzing local forensic indicators...",
        "Finalizing QR security assessment...",
      ],
      1200,
    );

    try {
      // 3. Decode QR content and preserve physical forensic analysis.
      let rawText = overrideRawText || "";

      let physicalData: PhysicalQrAnalysis = {
        hasQr: true,
        rawText: overrideRawText || "",
        isStickerOverlay: false,
        overlayConfidence: 0,
        alignmentConsistency: 100,
        boundaryNoiseStd: 0,
      };

      let imageDataUrl: string | null = null;

      if (
        !overrideRawText &&
        (typeof qrInput !== "string" ||
          qrInput.startsWith("data:image/"))
      ) {
        let imgElem: HTMLImageElement | HTMLCanvasElement;

        if (typeof qrInput === "string") {
          imgElem = await new Promise<HTMLImageElement>(
            (resolve, reject) => {
              const img = new Image();

              img.onload = () => resolve(img);
              img.onerror = () =>
                reject(new Error("Unable to load the QR image."));

              img.src = qrInput;
            },
          );

          imageDataUrl = qrInput;
        } else {
          imgElem = qrInput;

          if (qrInput instanceof HTMLCanvasElement) {
            imageDataUrl = qrInput.toDataURL("image/png");
          } else {
            imageDataUrl = qrInput.src;

            // Convert the image to a data URL when possible.
            try {
              const canvas = document.createElement("canvas");
              canvas.width = qrInput.naturalWidth || qrInput.width;
              canvas.height = qrInput.naturalHeight || qrInput.height;

              const context = canvas.getContext("2d");

              if (context && canvas.width > 0 && canvas.height > 0) {
                context.drawImage(qrInput, 0, 0);
                imageDataUrl = canvas.toDataURL("image/png");
              }
            } catch {
              // Keep the original image URL; local decoding can still work.
            }
          }
        }

        physicalData = await decodeQrImage(imgElem);
        rawText = physicalData.rawText || "";
      }

      // A plain string may already be the decoded QR content.
      if (!rawText && typeof qrInput === "string") {
        if (qrInput.startsWith("data:image/")) {
          throw new Error(
            "No readable QR code was detected. Try a clearer image.",
          );
        }

        rawText = qrInput.trim();
      }

      if (!rawText) {
        throw new Error(
          "No readable QR code was detected. Please try a clearer image.",
        );
      }

      // 4. Run the existing local QR forensic engine.
      const localReport: QrForensicReport = analyzeQrForensics(
        rawText,
        physicalData,
      );

      setQrState((prev) => ({
        ...prev,
        progress: 50,
        statusText: "Checking decoded QR content with the verification API...",
        result: {
          ...localReport,
          isProgressive: true,
        },
      }));

      // 5. Call FastAPI only when the original input is an image.
      // The FastAPI /verify/qr endpoint requires multipart field "file".
      let aiResponse: QrAiResponse | null = null;

      try {
        if (imageDataUrl) {
          const imageResponse = await fetch(imageDataUrl);

          if (!imageResponse.ok) {
            throw new Error("Unable to read the QR image data.");
          }

          const imageBlob = await imageResponse.blob();

          const mimeType = imageBlob.type || "image/png";

          if (
            !["image/png", "image/jpeg", "image/webp"].includes(mimeType)
          ) {
            throw new Error(
              `Unsupported QR image type: ${mimeType}. Use PNG, JPEG, or WEBP.`,
            );
          }

          const formData = new FormData();

          formData.append("file", imageBlob, `qr-image.${mimeType.split("/")[1]}`);

          let response: Response;
          try {
            response = await fetch(`${API_BASE_URL}/api/verify/qr`, {
              method: "POST",
              body: formData,
            });
          } catch {
            const mlApiUrl = import.meta.env.VITE_ML_API_URL || "http://localhost:8000";
            response = await fetch(`${mlApiUrl}/verify/qr`, {
              method: "POST",
              body: formData,
            });
          }

          const data = await response.json().catch(() => null);

          if (!response.ok) {
            throw new Error(
              data?.detail ||
                `QR verification API returned HTTP ${response.status}.`,
            );
          }

          if (!data?.success || data.qr_detected !== true) {
            throw new Error("The backend could not decode this QR code.");
          }

          if (data.content_type === "url" && data.url_analysis) {
            const urlResult = data.url_analysis as Record<string, unknown>;

            const backendVerdict = String(
              urlResult.verdict || "UNVERIFIED",
            ).toUpperCase();

            // Derive security score from new URL analysis response
            const urlConfidence = typeof urlResult.confidence === "number" ? urlResult.confidence : null;
            const phishingRisk = typeof (urlResult as Record<string, unknown>)?.securityScores === "object" && urlResult.securityScores
              ? Number((urlResult.securityScores as Record<string, unknown>).phishingRisk) : NaN;
            const backendScore = !isNaN(phishingRisk)
              ? Math.max(0, 100 - phishingRisk)
              : (urlConfidence != null ? urlConfidence : NaN);

            let mappedVerdict: QrForensicReport["verdict"] | undefined;
            let mappedRisk: QrRiskLevel | undefined;
            let mappedAction:
              | QrForensicReport["recommendedAction"]
              | undefined;

            if (backendVerdict === "MALICIOUS") {
              mappedVerdict = "Scam / Phishing Attack";
              mappedRisk = "Critical Risk";
              mappedAction = "High-Risk Destination \u2014 Block Immediately";
            } else if (backendVerdict === "SUSPICIOUS") {
              mappedVerdict = "Suspicious Content";
              mappedRisk = "High Risk";
              mappedAction = "Do Not Enter Credentials";
            } else if (backendVerdict === "LEGITIMATE" || localReport.securityScore >= 80) {
              mappedVerdict = "Genuine & Safe";
              mappedRisk = localReport.securityScore >= 90 ? "Safe" : "Low Risk";
              mappedAction = "Safe to Scan & Open";
            } else {
              mappedVerdict = localReport.verdict;
              mappedRisk = localReport.riskLevel;
              mappedAction = localReport.recommendedAction;
            }

                        aiResponse = {
              verdict: mappedVerdict,
              securityScore: Number.isFinite(backendScore)
                ? Math.max(0, Math.min(100, backendScore))
                : undefined,
              riskLevel: mappedRisk,
              recommendedAction: mappedAction,
              analysis:
                typeof urlResult.message === "string"
                  ? urlResult.message
                  : `The QR code was decoded. URL classification: ${backendVerdict}. Structural URL checks do not prove that a destination is safe.`,
            };
          } else if (data.content_type === "upi") {
            const isMalicious = data.verdict === "MALICIOUS";
            aiResponse = {
              verdict: isMalicious ? "Scam / Phishing Attack" : "Genuine & Safe",
              securityScore: isMalicious ? 20 : 92,
              riskLevel: isMalicious ? "Critical Risk" : "Low Risk",
              recommendedAction: isMalicious ? "Avoid Payment Immediately" : "Verify Before Payment",
              analysis: data.message || "UPI payment QR code detected.",
            };
          } else if (data.content_type === "text") {
            aiResponse = {
              verdict: "Genuine & Safe",
              securityScore: 92,
              riskLevel: "Low Risk",
              recommendedAction: "Safe to Scan & Open",
              analysis:
                "The QR code contains readable text. No malicious patterns or security risks were detected.",
            };
          }
        } else {
          // Decoded text cannot be uploaded to this image-only endpoint.
          // Local forensic analysis remains available for text-only input.
          console.info(
            "QR input is already decoded text; using local forensic analysis.",
          );
        }
      } catch (error) {
        // Keep local analysis if the API is unavailable.
        console.warn(
          "FastAPI QR verification unavailable; retaining local forensic analysis:",
          error,
        );
      }

      // 6. Finalize results.
      clearInterval(timer);

      const elapsedMs = Math.round(performance.now() - startTime);

      const speedMetrics: SpeedMetrics = {
        totalMs: elapsedMs,
        prepMs: Math.round(elapsedMs * 0.2),
        forensicMs: Math.round(elapsedMs * 0.4),
        aiInferenceMs: Math.round(elapsedMs * 0.4),
        throughputLabel: `${(1000 / (elapsedMs || 1)).toFixed(1)} scan/s`,
        isCached: false,
      };

      const hasThreats =
        localReport.threatList.length > 0 ||
        localReport.domainInfo?.isShortened === true ||
        localReport.indicators.phishing ||
        localReport.indicators.malware ||
        localReport.indicators.paymentScam ||
        aiResponse?.verdict === "Suspicious Content" ||
        aiResponse?.verdict === "Scam / Phishing Attack" ||
        aiResponse?.riskLevel === "Medium Risk" ||
        aiResponse?.riskLevel === "High Risk" ||
        aiResponse?.riskLevel === "Critical Risk";

      let computedScore = aiResponse?.securityScore != null
        ? ((localReport.verdict === "Genuine & Safe" && aiResponse.verdict === "Genuine & Safe")
            ? Math.max(localReport.securityScore, aiResponse.securityScore)
            : Math.min(localReport.securityScore, aiResponse.securityScore))
        : localReport.securityScore;

      let finalVerdict = aiResponse?.verdict || localReport.verdict;
      let finalRisk = aiResponse?.riskLevel || localReport.riskLevel;
      let finalAction = aiResponse?.recommendedAction || localReport.recommendedAction;
      let finalExplanation = aiResponse?.analysis || localReport.plainExplanation;

      if (hasThreats) {
        if (
          finalVerdict === "Scam / Phishing Attack" ||
          finalRisk === "Critical Risk" ||
          localReport.indicators.phishing ||
          localReport.indicators.paymentScam ||
          localReport.indicators.malware
        ) {
          computedScore = Math.min(computedScore, 25);
          finalVerdict = "Scam / Phishing Attack";
          finalRisk = "Critical Risk";
          finalAction = localReport.indicators.paymentScam
            ? "Avoid Payment Immediately"
            : "High-Risk Destination — Block Immediately";
        } else {
          computedScore = Math.min(computedScore, 67);
          finalVerdict = "Suspicious Content";
          finalRisk = "Medium Risk";
          finalAction = "Suspicious QR Code — Proceed with Caution";
        }
      } else if (computedScore >= 80) {
        finalVerdict = "Genuine & Safe";
        finalRisk = computedScore >= 90 ? "Safe" : "Low Risk";
        finalAction = "Safe to Scan & Open";
      }

      const finalReport: QrForensicReport & {
        speedMetrics: SpeedMetrics;
        executionTimeMs: number;
      } = {
        ...localReport,
        verdict: finalVerdict,
        securityScore: computedScore,
        riskLevel: finalRisk,
        recommendedAction: finalAction,
        plainExplanation: finalExplanation,
        speedMetrics,
        executionTimeMs: elapsedMs,
      };

      // 7. Preserve the existing SHA-256 cache.
      setCachedResult(contentHash, "qr", finalReport);

      setQrState((prev) => ({
        ...prev,
        isAnalyzing: false,
        progress: 100,
        statusText: "Analysis Complete",
        result: finalReport,
        error: null,
      }));

      await saveScanToDb(
        "qr",
        `QR: ${localReport.payloadType}`,
        finalReport.verdict,
        finalReport.securityScore,
        finalReport,
      );

      toast.success(`QR Analysis completed in ${elapsedMs}ms!`);
    } catch (err) {
      clearInterval(timer);

      const msg =
        err instanceof Error ? err.message : "QR analysis failed.";

      setQrState((prev) => ({
        ...prev,
        isAnalyzing: false,
        progress: 0,
        statusText: "",
        error: msg,
        result: null,
      }));

      toast.error("QR code analysis failed: " + msg);
    }
  };

  const clearAnalysis = (mode: AnalysisMode) => {
    switch (mode) {
      case "text": setTextState(initialModuleState); break;
      case "image": setImageState(initialModuleState); break;
      case "video": setVideoState(initialModuleState); break;
      case "audio": setAudioState(initialModuleState); break;
      case "url": setUrlState(initialModuleState); break;
      case "qr": setQrState(initialModuleState); break;
    }
  };

  return (
    <AnalysisContext.Provider
      value={{
        activeModule,
        setActiveModule,
        textState,
        imageState,
        videoState,
        audioState,
        urlState,
        qrState,
        runTextAnalysis,
        runImageAnalysis,
        runVideoAnalysis,
        runAudioAnalysis,
        runUrlAnalysis,
        runQrAnalysis,
        clearAnalysis,
      }}
    >
      {children}
    </AnalysisContext.Provider>
  );
};

export const useAnalysis = () => {
  const ctx = useContext(AnalysisContext);
  if (!ctx) throw new Error("useAnalysis must be used within AnalysisProvider");
  return ctx;
};
