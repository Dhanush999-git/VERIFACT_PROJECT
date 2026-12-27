import { useState } from "react";
import {
  AlertTriangle,
  BadgeCheck,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileCheck2,
  HelpCircle,
  Info,
  Loader2,
  Newspaper,
  RefreshCw,
  RotateCcw,
  Scale,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";

import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Textarea } from "@/components/ui/textarea";

import { useAnalysis } from "@/contexts/AnalysisContext";

/* ============================================================
   TYPES
   ============================================================ */

interface ClassifierResult {
  verdict?: string;
  label?: string;
  raw_label?: string;
  confidence?: number;
  real_probability?: number;
  fake_probability?: number;
  model_name?: string;
  model?: string;
  explanation?: string;
  probabilities?: Record<string, number>;
  device?: string;
}

interface FactCheckItem {
  claim?: string;
  publisher?: string;
  publisher_site?: string;
  title?: string;
  url?: string;
  review_date?: string;
  rating?: string;
  normalized_rating?: string;
  language_code?: string;
  relevance_score?: number;
  publisher_quality?: number;
  relevant?: boolean;
}

interface WebEvidenceItem {
  title?: string;
  publisher?: string;
  google_news_url?: string;
  publisher_url?: string;
  article_url?: string;
  published?: string;
  description?: string;
  article_text?: string;
  evidence_text?: string;
  evidence_type?: string;
  resolved?: boolean;
  extracted?: boolean;
}

interface EvidenceResult {
  evidence?: string;
  proposition_relationship?: string;
  proposition_confidence?: number;
  nli_verdict?: string;
  nli_confidence?: number;
  final_evidence_verdict?: string;
  correction_reason?: string;
  evidence_score?: number;
  similarity?: number;
  keyword_overlap?: number;
  concept_overlap?: number;
  directness?: number;
  usefulness?: number;
  source?: string;
  source_quality?: number;
  evidence_type?: string;
  title?: string;
  url?: string;
  published?: string;
}

interface SourceResult {
  source?: string;
  source_quality?: number;
  verdict?: string;
  strength?: number;
  evidence_count?: number;
  best_evidence?: string;
}

interface EvidenceVerification {
  claim?: string;
  final_verdict?: string;
  confidence?: number;
  scores?: {
    supports?: number;
    refutes?: number;
    neutral?: number;
  };
  source_summary?: {
    total_sources?: number;
    supporting_sources?: number;
    refuting_sources?: number;
    neutral_sources?: number;
    conflicting_sources?: number;
  };
  source_results?: SourceResult[];
  evidence_count?: number;
  evidence_results?: EvidenceResult[];
}

interface ClaimItem {
  id: number;
  claim: string;
  original_sentence?: string;
  verdict: "REAL" | "FAKE" | "UNVERIFIED";
  confidence: number;
  reason?: string;
  factcheck_used?: boolean;
  fact_checks?: FactCheckItem[];
  supporting_evidence?: EvidenceResult[];
  refuting_evidence?: EvidenceResult[];
  neutral_evidence?: EvidenceResult[];
  has_numbers?: boolean;
  has_dates?: boolean;
  has_entities?: boolean;
}

interface FactCheckResult {
  overall_verdict?: "REAL" | "FAKE" | "MIXED" | "UNVERIFIED";
  overall_confidence?: number;
  confidence?: number;
  explanation?: string;
  reason?: string;
  extracted_claims?: ClaimItem[];
  retrieved_sources?: number;
  evaluated_passages?: number;
  supporting_evidence?: EvidenceResult[];
  refuting_evidence?: EvidenceResult[];
  unverified_claims?: ClaimItem[];
}

interface TextVerificationResult {
  text?: string;
  stage1Complete?: boolean;
  stage2Loading?: boolean;
  stage2Complete?: boolean;
  stage2Error?: string | null;

  model_result?: ClassifierResult | null;
  fact_check_result?: FactCheckResult | null;

  // backward compatibility fields
  verdict?: "REAL" | "FAKE" | "MIXED" | "UNVERIFIED";
  confidence?: number;
  reason?: string;
  has_claims?: boolean;
  total_claims?: number;
  supported_count?: number;
  refuted_count?: number;
  unverified_count?: number;
  claims?: ClaimItem[];
  skipped_sentences?: Array<{ text: string; reason: string }>;
  factcheck_used?: boolean;
  classifier?: ClassifierResult;
  fact_checks?: FactCheckItem[];
  web_evidence?: WebEvidenceItem[];
  evidence_verification?: EvidenceVerification;
  executionTimeMs?: number;
  speedMetrics?: {
    totalMs?: number;
    throughputLabel?: string;
  };
}

/* ============================================================
   HELPERS
   ============================================================ */

const formatPercent = (value?: number) => {
  if (!Number.isFinite(Number(value))) {
    return "0.00%";
  }
  return `${(Number(value) * 100).toFixed(2)}%`;
};

const formatScorePercent = (value?: number) => {
  if (!Number.isFinite(Number(value))) {
    return "0.0%";
  }
  return `${(Number(value) * 100).toFixed(1)}%`;
};

const verdictConfig = {
  REAL: {
    label: "REAL",
    description: "The available evidence supports this content.",
    className: "border-success/40 bg-success/10 text-success",
    badgeClass: "bg-success/20 text-success border-success/40",
    icon: ShieldCheck,
  },
  FAKE: {
    label: "FAKE",
    description: "The available evidence contradicts this content.",
    className: "border-destructive/40 bg-destructive/10 text-destructive",
    badgeClass: "bg-destructive/20 text-destructive border-destructive/40",
    icon: ShieldAlert,
  },
  MIXED: {
    label: "MIXED",
    description: "Contains a mixture of supported and contradicted claims.",
    className: "border-amber-500/40 bg-amber-500/10 text-amber-500",
    badgeClass: "bg-amber-500/20 text-amber-500 border-amber-500/40",
    icon: Scale,
  },
  UNVERIFIED: {
    label: "UNVERIFIED",
    description: "Insufficient reliable evidence was found to verify this content.",
    className: "border-warning/40 bg-warning/10 text-warning",
    badgeClass: "bg-warning/20 text-warning border-warning/40",
    icon: HelpCircle,
  },
} as const;

/* ============================================================
   COMPONENT
   ============================================================ */

export const TextVerification = () => {
  const {
    textState,
    runTextAnalysis,
    clearAnalysis,
  } = useAnalysis();

  const [text, setText] = useState(
    textState.input || ""
  );

  const [expandedClaimId, setExpandedClaimId] = useState<number | null>(null);
  const [showAdditionalSources, setShowAdditionalSources] = useState(false);

  const result = textState.result as TextVerificationResult | null;
  const isAnalyzing = textState.isAnalyzing;

  /* ==========================================================
     ANALYZE ACTION
     ========================================================== */

  const analyzeText = async () => {
    const trimmedText = text.trim();

    if (!trimmedText) {
      toast.error("Please enter a claim or news statement to verify.");
      return;
    }

    if (trimmedText.length > 10000) {
      toast.error("Text is too long. Maximum length is 10,000 characters.");
      return;
    }

    await runTextAnalysis(trimmedText);
  };

  /* ==========================================================
     CLEAR ACTION
     ========================================================== */

  const clearText = () => {
    setText("");
    setExpandedClaimId(null);
    clearAnalysis("text");
  };

  /* ==========================================================
     DERIVED DATA
     ========================================================== */

  // STAGE 1: DistilBERT Model Result
  const modelResult: ClassifierResult | null =
    result?.model_result || result?.classifier || null;

  const hasModelResult = Boolean(
    modelResult && (modelResult.verdict || modelResult.label)
  );

  const modelVerdictRaw = String(
    modelResult?.verdict || modelResult?.label || "REAL"
  ).toUpperCase();

  const isModelReal = modelVerdictRaw === "REAL";
  const modelVerdict = isModelReal ? "REAL" : "FAKE";

  const modelConfidence = Number(modelResult?.confidence || 0);

  // Class probabilities
  const classifierProbabilities = modelResult?.probabilities || {};
  const rawRealProb =
    modelResult?.real_probability ??
    Number(
      classifierProbabilities.LABEL_0 ??
      classifierProbabilities["0"] ??
      (isModelReal ? modelConfidence : 1 - modelConfidence)
    );
  const rawFakeProb =
    modelResult?.fake_probability ??
    Number(
      classifierProbabilities.LABEL_1 ??
      classifierProbabilities["1"] ??
      (isModelReal ? 1 - modelConfidence : modelConfidence)
    );

  const realProbability = Math.max(0, Math.min(1, rawRealProb));
  const fakeProbability = Math.max(0, Math.min(1, rawFakeProb));

  const modelExplanation =
    modelResult?.explanation ||
    `The DistilBERT model classified this news text as ${modelVerdict} (${(modelConfidence * 100).toFixed(1)}% confidence) based on stylistic and linguistic patterns.`;

  // STAGE 2 - 6: Fact-Checking Result
  const factCheck: FactCheckResult | null =
    result?.fact_check_result || (result?.stage2Complete ? (result as FactCheckResult) : null);

  const hasFactCheckResult = Boolean(
    result?.stage2Complete && factCheck
  );

  const isStage2Loading = Boolean(
    result?.stage2Loading || (isAnalyzing && hasModelResult)
  );

  const stage2Error = result?.stage2Error || null;

  const factCheckVerdictRaw = String(
    factCheck?.overall_verdict ?? result?.verdict ?? "UNVERIFIED"
  ).toUpperCase();

  const factCheckVerdict =
    factCheckVerdictRaw === "REAL" ||
    factCheckVerdictRaw === "FAKE" ||
    factCheckVerdictRaw === "MIXED" ||
    factCheckVerdictRaw === "UNVERIFIED"
      ? factCheckVerdictRaw
      : "UNVERIFIED";

  const factCheckConfig =
    verdictConfig[factCheckVerdict as keyof typeof verdictConfig] ||
    verdictConfig.UNVERIFIED;

  const FactCheckIcon = factCheckConfig.icon;

  const factCheckConfidence = Number(
    factCheck?.overall_confidence ?? factCheck?.confidence ?? result?.confidence ?? 0
  );

  const factCheckExplanation =
    factCheck?.explanation ??
    factCheck?.reason ??
    result?.reason ??
    "The content was evaluated using retrieved authoritative evidence.";

  const claims: ClaimItem[] =
    factCheck?.extracted_claims ||
    result?.claims ||
    [];

  const retrievedSourcesCount =
    typeof factCheck?.retrieved_sources === "number"
      ? factCheck.retrieved_sources
      : (result?.web_evidence?.length ?? 0);

  const evaluatedPassagesCount =
    typeof factCheck?.evaluated_passages === "number"
      ? factCheck.evaluated_passages
      : (result?.evidence_verification?.evidence_results?.length ?? 0);

  // Disagreement detection between Stage 1 (Stylistic DistilBERT) and Stage 2 (Evidence Fact-Checking)
  const hasDisagreement =
    hasModelResult &&
    hasFactCheckResult &&
    (
      (modelVerdict === "REAL" && factCheckVerdict === "FAKE") ||
      (modelVerdict === "FAKE" && factCheckVerdict === "REAL") ||
      (factCheckVerdict === "UNVERIFIED" && modelConfidence > 0.70)
    );

  /* ==========================================================
     RENDER
     ========================================================== */

  return (
    <div className="w-full space-y-6">

      {/* ======================================================
          INPUT SECTION
          ====================================================== */}
      <Card className="glass-panel p-5">
        <div className="flex items-center justify-between mb-3">
          <div>
            <p className="font-semibold text-base">
              Enter News Text or Statement
            </p>
            <p className="text-xs text-muted-foreground mt-1">
              VeriFact runs AI Fake News Detection first, followed by multi-source evidence retrieval and ModernBERT NLI fact-checking.
            </p>
          </div>

          <span className="text-xs font-mono text-muted-foreground">
            {text.length}/10000
          </span>
        </div>

        <Textarea
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Example: Scientists confirm James Webb Space Telescope observed the earliest known galaxy cluster forming 13 billion years ago."
          disabled={isAnalyzing}
          className="min-h-[160px] resize-y bg-background/40 font-normal leading-relaxed"
        />

        <div className="flex gap-3 mt-4">
          <Button
            onClick={analyzeText}
            disabled={isAnalyzing || !text.trim()}
            className="flex-1 shadow-md"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                {textState.statusText || "Verifying..."}
              </>
            ) : (
              <>
                <ShieldCheck className="w-4 h-4 mr-2" />
                Verify News Text
              </>
            )}
          </Button>

          {text && !isAnalyzing && (
            <Button
              variant="outline"
              onClick={clearText}
            >
              Clear
            </Button>
          )}
        </div>
      </Card>

      {/* ======================================================
          INITIAL LOADING (Stage 1 in progress)
          ====================================================== */}
      {isAnalyzing && !hasModelResult && (
        <Card className="glass-panel p-5 border-primary/30">
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm font-medium flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-primary" />
              {textState.statusText || "1. Running AI Fake News Detection..."}
            </span>
            <span className="text-xs text-muted-foreground font-mono">
              {textState.progress}%
            </span>
          </div>
          <Progress value={textState.progress} className="h-2" />
          <p className="text-xs text-muted-foreground mt-2">
            Executing DistilBERT neural classification model...
          </p>
        </Card>
      )}

      {/* ======================================================
          FATAL ERROR (Stage 1 failed)
          ====================================================== */}
      {textState.error && !hasModelResult && !isAnalyzing && (
        <Card className="border-destructive/40 bg-destructive/5 p-5">
          <div className="flex gap-3">
            <AlertTriangle className="w-5 h-5 text-destructive shrink-0" />
            <div>
              <p className="font-semibold text-destructive">
                Verification Failed
              </p>
              <p className="text-sm text-muted-foreground mt-1">
                {textState.error}
              </p>
            </div>
          </div>
        </Card>
      )}

      {/* ======================================================
          RESULTS WORKFLOW CONTAINER
          ====================================================== */}
      {hasModelResult && (
        <div className="space-y-6">

          {/* ==================================================
              CARD 1: AI FAKE NEWS DETECTION (DistilBERT)
              MUST ALWAYS APPEAR FIRST
              ================================================== */}
          <Card
            className={`p-6 border transition-all ${
              isModelReal
                ? "border-success/40 bg-success/5 shadow-sm"
                : "border-destructive/40 bg-destructive/5 shadow-sm"
            }`}
          >
            <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-5">
              
              <div className="flex items-start gap-4">
                <div
                  className={`w-13 h-13 rounded-2xl flex items-center justify-center p-3 shrink-0 ${
                    isModelReal
                      ? "bg-success/20 text-success"
                      : "bg-destructive/20 text-destructive"
                  }`}
                >
                  <Brain className="w-7 h-7" />
                </div>

                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-xs font-bold uppercase tracking-wider text-primary bg-primary/10 px-2.5 py-0.5 rounded-full border border-primary/20">
                      Stage 1 · Linguistic Classifier
                    </span>
                    <span className="text-xs text-muted-foreground font-mono">
                      {modelResult?.model_name || "GhostFaith/distilbert-fakenews"}
                    </span>
                  </div>

                  <h2 className="text-2xl font-black tracking-tight mt-1">
                    AI Fake News Detection
                  </h2>

                  <div className="flex items-center gap-3 mt-2">
                    <span className="text-xs uppercase font-medium text-muted-foreground">
                      Prediction:
                    </span>
                    <span
                      className={`px-3 py-1 rounded-full text-xs font-black uppercase tracking-wider border ${
                        isModelReal
                          ? "border-success/50 bg-success/20 text-success"
                          : "border-destructive/50 bg-destructive/20 text-destructive"
                      }`}
                    >
                      {modelVerdict}
                    </span>
                    <span className="text-sm font-semibold">
                      Model Confidence: {(modelConfidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>

              {/* Probability Breakdown Pills */}
              <div className="grid grid-cols-2 gap-2.5 min-w-[240px]">
                <div className="rounded-xl border border-border/50 bg-background/50 p-3 text-center">
                  <p className="text-[10px] uppercase font-bold tracking-wider text-muted-foreground">
                    Real Probability
                  </p>
                  <p className="text-lg font-black text-success mt-0.5">
                    {(realProbability * 100).toFixed(2)}%
                  </p>
                </div>

                <div className="rounded-xl border border-border/50 bg-background/50 p-3 text-center">
                  <p className="text-[10px] uppercase font-bold tracking-wider text-muted-foreground">
                    Fake Probability
                  </p>
                  <p className="text-lg font-black text-destructive mt-0.5">
                    {(fakeProbability * 100).toFixed(2)}%
                  </p>
                </div>
              </div>

            </div>

            {/* Probability Progress Bar */}
            <div className="mt-4 pt-3 border-t border-border/30">
              <div className="flex justify-between text-xs text-muted-foreground mb-1.5 font-medium">
                <span>Real: {(realProbability * 100).toFixed(1)}%</span>
                <span>Fake: {(fakeProbability * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full h-2 rounded-full bg-destructive/30 overflow-hidden flex">
                <div
                  className="h-full bg-success transition-all duration-500"
                  style={{ width: `${Math.max(0, Math.min(100, realProbability * 100))}%` }}
                />
              </div>
            </div>

            {/* Explanation & Methodology Note */}
            <div className="mt-4 rounded-xl border border-border/40 bg-background/40 p-3.5 space-y-2">
              <div className="flex items-start gap-2">
                <Info className="w-4 h-4 text-primary shrink-0 mt-0.5" />
                <p className="text-xs text-foreground leading-relaxed font-medium">
                  {modelExplanation}
                </p>
              </div>

              <p className="text-[11px] text-muted-foreground/80 leading-normal pl-6">
                <strong>Important:</strong> The DistilBERT prediction represents the model's classification of stylistic and linguistic patterns in the news text. It is not independent proof that the factual claims are true or false.
              </p>
            </div>
          </Card>

          {/* ==================================================
              STAGE 2 LOADING BAR (While fact checking executes)
              ================================================== */}
          {isStage2Loading && (
            <Card className="glass-panel p-5 border-primary/40 bg-primary/5">
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm font-semibold flex items-center gap-2">
                  <Loader2 className="w-4 h-4 animate-spin text-primary" />
                  {textState.statusText || "Running Fact-Check Verification..."}
                </span>
                <span className="text-xs font-mono text-muted-foreground">
                  {textState.progress}%
                </span>
              </div>
              <Progress value={textState.progress} className="h-2" />
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mt-3 text-[11px] text-muted-foreground">
                <span className="flex items-center gap-1.5">
                  <CheckCircle2 className="w-3.5 h-3.5 text-success" />
                  1. DistilBERT Classified
                </span>
                <span className="flex items-center gap-1.5">
                  <Loader2 className="w-3.5 h-3.5 text-primary animate-spin" />
                  2. Extracting Claims
                </span>
                <span className="flex items-center gap-1.5">
                  <Newspaper className="w-3.5 h-3.5" />
                  3. Searching RSS Sources
                </span>
                <span className="flex items-center gap-1.5">
                  <Scale className="w-3.5 h-3.5" />
                  4. ModernBERT NLI
                </span>
              </div>
            </Card>
          )}

          {/* ==================================================
              STAGE 2 SERVICE ERROR (If fact check failed)
              Preserves Stage 1 Card 1 on screen!
              ================================================== */}
          {stage2Error && (
            <Card className="border-warning/40 bg-warning/5 p-4">
              <div className="flex gap-3">
                <AlertTriangle className="w-5 h-5 text-warning shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-warning text-sm">
                    Fact-Check Verification Service Unavailable
                  </p>
                  <p className="text-xs text-muted-foreground mt-1">
                    {stage2Error}
                  </p>
                  <p className="text-[11px] text-muted-foreground/70 mt-1">
                    The completed AI Fake News classification above remains valid and is preserved.
                  </p>
                </div>
              </div>
            </Card>
          )}

          {/* ==================================================
              CARD 2: FACT-CHECK VERIFICATION
              MUST ALWAYS APPEAR SECOND
              ================================================== */}
          {hasFactCheckResult && (
            <Card className={`p-6 border ${factCheckConfig.className}`}>
              <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-5">
                
                <div className="flex items-start gap-4">
                  <div className="w-13 h-13 rounded-2xl flex items-center justify-center p-3 shrink-0 bg-background/50">
                    <FactCheckIcon className="w-7 h-7" />
                  </div>

                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-xs font-bold uppercase tracking-wider text-primary bg-primary/10 px-2.5 py-0.5 rounded-full border border-primary/20">
                        Stage 2 · Evidence Pipeline
                      </span>
                      <span className="text-xs text-muted-foreground">
                        Method: Evidence-Based Fact Checking
                      </span>
                    </div>

                    <h2 className="text-2xl font-black tracking-tight mt-1">
                      Fact-Check Verification
                    </h2>

                    <div className="flex items-center gap-3 mt-2 flex-wrap">
                      <span className="text-xs uppercase font-medium opacity-80">
                        Overall Fact-Check Verdict:
                      </span>
                      <span className={`px-3 py-1 rounded-full text-xs font-black uppercase tracking-wider border ${factCheckConfig.badgeClass}`}>
                        {factCheckVerdict}
                      </span>
                      {factCheckConfidence > 0 && (
                        <span className="text-sm font-semibold opacity-90">
                          Confidence: {(factCheckConfidence * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                {/* Evidence Metrics Summary */}
                <div className="grid grid-cols-2 gap-2.5 min-w-[240px]">
                  <div className="rounded-xl border border-border/50 bg-background/50 p-3 text-center">
                    <p className="text-[10px] uppercase font-bold tracking-wider text-muted-foreground">
                      Evidence Sources
                    </p>
                    <p className="text-2xl font-black mt-0.5">
                      {retrievedSourcesCount}
                    </p>
                  </div>

                  <div className="rounded-xl border border-border/50 bg-background/50 p-3 text-center">
                    <p className="text-[10px] uppercase font-bold tracking-wider text-muted-foreground">
                      Evaluated Passages
                    </p>
                    <p className="text-2xl font-black mt-0.5">
                      {evaluatedPassagesCount}
                    </p>
                  </div>
                </div>

              </div>

              {/* Explanation */}
              <div className="mt-4 rounded-xl border border-border/40 bg-background/40 p-4">
                <p className="text-xs uppercase tracking-wider text-muted-foreground font-semibold mb-1">
                  Fact-Check Explanation
                </p>
                <p className="text-sm leading-relaxed text-foreground font-medium">
                  {factCheckExplanation}
                </p>
              </div>

              {/* Disagreement / Nuance Notice */}
              {hasDisagreement && (
                <div className="mt-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5">
                  <div className="flex items-start gap-2.5">
                    <Scale className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                    <div>
                      <p className="text-xs font-bold text-amber-500 uppercase tracking-wide">
                        Methodology Comparison & Nuance Notice
                      </p>
                      <p className="text-xs text-foreground/90 mt-1 leading-relaxed">
                        The DistilBERT model classified this text as <strong>{modelVerdict}</strong> based on stylistic and linguistic patterns, while external evidence fact-checking concluded <strong>{factCheckVerdict}</strong>. DistilBERT analyzes syntax and writing patterns without web verification, whereas evidence-based fact-checking retrieves and evaluates primary news sources with ModernBERT NLI. External evidence takes precedence for real-world factual claims.
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </Card>
          )}

          {/* ==================================================
              SECTION 3: INDIVIDUAL CLAIM ANALYSIS
              MUST ALWAYS APPEAR THIRD
              ================================================== */}
          {hasFactCheckResult && (
            <Card className="glass-panel p-5">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
                <div className="flex items-center gap-2">
                  <FileCheck2 className="w-5 h-5 text-primary" />
                  <div>
                    <h3 className="font-bold text-lg">
                      Individual Claim Analysis
                    </h3>
                    <p className="text-xs text-muted-foreground">
                      Each extracted factual assertion cross-checked against retrieved news evidence.
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2 flex-wrap">
                  <span className="px-2.5 py-1 rounded-full text-xs font-medium border border-border/50 bg-background/50">
                    Total: {claims.length}
                  </span>
                  <span className="px-2.5 py-1 rounded-full text-xs font-medium border border-success/30 bg-success/10 text-success">
                    ✓ Supported: {result?.supported_count ?? claims.filter(c => c.verdict === "REAL").length}
                  </span>
                  <span className="px-2.5 py-1 rounded-full text-xs font-medium border border-destructive/30 bg-destructive/10 text-destructive">
                    ✗ Refuted: {result?.refuted_count ?? claims.filter(c => c.verdict === "FAKE").length}
                  </span>
                  <span className="px-2.5 py-1 rounded-full text-xs font-medium border border-warning/30 bg-warning/10 text-warning">
                    ? Unverified: {result?.unverified_count ?? claims.filter(c => c.verdict === "UNVERIFIED").length}
                  </span>
                </div>
              </div>

              {/* No claims extracted */}
              {claims.length === 0 && (
                <div className="rounded-xl border border-warning/30 bg-warning/5 p-4 text-sm text-muted-foreground">
                  <p className="font-medium text-warning mb-1">
                    No Verifiable Factual Claims Extracted
                  </p>
                  <p className="text-xs">
                    {factCheckExplanation || "The submitted text contains conversational statements, questions, or subjective opinions rather than verifiable factual claims."}
                  </p>
                </div>
              )}

              {/* Claims Breakdown List */}
              <div className="space-y-3.5">
                {claims.map((claim) => {
                  const isExpanded = expandedClaimId === claim.id;
                  const cConfig =
                    verdictConfig[claim.verdict as keyof typeof verdictConfig] ||
                    verdictConfig.UNVERIFIED;
                  const CIcon = cConfig.icon;

                  const hasEvidence =
                    (claim.supporting_evidence && claim.supporting_evidence.length > 0) ||
                    (claim.refuting_evidence && claim.refuting_evidence.length > 0);

                  return (
                    <div
                      key={claim.id}
                      className="rounded-xl border border-border/50 bg-background/30 overflow-hidden transition-all shadow-sm"
                    >
                      {/* Claim Header Accordion Bar */}
                      <div
                        onClick={() => setExpandedClaimId(isExpanded ? null : claim.id)}
                        className="p-4 flex flex-col md:flex-row md:items-center justify-between gap-3 cursor-pointer hover:bg-background/50 transition-colors"
                      >
                        <div className="flex items-start gap-3 flex-1 min-w-0">
                          <span className="w-6 h-6 rounded-full flex items-center justify-center bg-primary/10 text-primary text-xs font-bold shrink-0 mt-0.5">
                            {claim.id}
                          </span>
                          <div className="flex-1 min-w-0">
                            <p className="font-semibold text-sm md:text-base leading-snug">
                              "{claim.claim}"
                            </p>
                            {claim.reason && (
                              <p className="text-xs text-muted-foreground mt-1 line-clamp-1">
                                {claim.reason}
                              </p>
                            )}
                          </div>
                        </div>

                        <div className="flex items-center gap-3 shrink-0 self-end md:self-center">
                          <span
                            className={`px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider border flex items-center gap-1.5 ${cConfig.badgeClass}`}
                          >
                            <CIcon className="w-3.5 h-3.5" />
                            {claim.verdict}
                          </span>
                          {isExpanded ? (
                            <ChevronUp className="w-4 h-4 text-muted-foreground" />
                          ) : (
                            <ChevronDown className="w-4 h-4 text-muted-foreground" />
                          )}
                        </div>
                      </div>

                      {/* Expanded Claim Details */}
                      {isExpanded && (
                        <div className="p-4 pt-0 border-t border-border/30 space-y-4 text-xs">
                          
                          {/* Claim Explanation */}
                          <div className="rounded-lg bg-background/40 p-3 mt-3">
                            <span className="font-bold text-foreground">Explanation: </span>
                            <span className="text-muted-foreground">
                              {claim.reason || "Evaluated against retrieved external news sources."}
                            </span>
                          </div>

                          {/* Supporting Evidence Passages */}
                          {claim.supporting_evidence && claim.supporting_evidence.length > 0 && (
                            <div>
                              <p className="text-xs font-bold uppercase tracking-wider text-success mb-2 flex items-center gap-1.5">
                                <CheckCircle2 className="w-3.5 h-3.5" />
                                Supporting Evidence ({claim.supporting_evidence.length})
                              </p>
                              <div className="space-y-2">
                                {claim.supporting_evidence.map((ev, evIdx) => (
                                  <div
                                    key={evIdx}
                                    className="rounded-lg border border-success/30 bg-success/5 p-3 text-xs space-y-1.5"
                                  >
                                    <div className="flex items-center justify-between gap-2 flex-wrap">
                                      <span className="font-bold text-foreground">
                                        {ev.source || "News Source"}
                                      </span>
                                      {ev.published && (
                                        <span className="text-muted-foreground text-[10px]">
                                          {ev.published}
                                        </span>
                                      )}
                                    </div>
                                    {ev.title && (
                                      <p className="font-medium text-foreground/90">
                                        {ev.title}
                                      </p>
                                    )}
                                    <p className="text-muted-foreground italic leading-relaxed">
                                      "{ev.evidence}"
                                    </p>
                                    {ev.url && (
                                      <a
                                        href={ev.url}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="inline-flex items-center gap-1 text-primary hover:underline pt-1 text-[11px] font-medium"
                                      >
                                        <span>Read article at {ev.source || "publisher"}</span>
                                        <ExternalLink className="w-3 h-3" />
                                      </a>
                                    )}
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}

                          {/* Refuting Evidence Passages */}
                          {claim.refuting_evidence && claim.refuting_evidence.length > 0 && (
                            <div>
                              <p className="text-xs font-bold uppercase tracking-wider text-destructive mb-2 flex items-center gap-1.5">
                                <XCircle className="w-3.5 h-3.5" />
                                Contradicting Evidence ({claim.refuting_evidence.length})
                              </p>
                              <div className="space-y-2">
                                {claim.refuting_evidence.map((ev, evIdx) => (
                                  <div
                                    key={evIdx}
                                    className="rounded-lg border border-destructive/30 bg-destructive/5 p-3 text-xs space-y-1.5"
                                  >
                                    <div className="flex items-center justify-between gap-2 flex-wrap">
                                      <span className="font-bold text-foreground">
                                        {ev.source || "News Source"}
                                      </span>
                                      {ev.published && (
                                        <span className="text-muted-foreground text-[10px]">
                                          {ev.published}
                                        </span>
                                      )}
                                    </div>
                                    {ev.title && (
                                      <p className="font-medium text-foreground/90">
                                        {ev.title}
                                      </p>
                                    )}
                                    <p className="text-muted-foreground italic leading-relaxed">
                                      "{ev.evidence}"
                                    </p>
                                    {ev.url && (
                                      <a
                                        href={ev.url}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="inline-flex items-center gap-1 text-primary hover:underline pt-1 text-[11px] font-medium"
                                      >
                                        <span>Read article at {ev.source || "publisher"}</span>
                                        <ExternalLink className="w-3 h-3" />
                                      </a>
                                    )}
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}

                          {/* Unverified note */}
                          {claim.verdict === "UNVERIFIED" && !hasEvidence && (
                            <div className="p-3 rounded-lg border border-warning/30 bg-warning/5 text-xs text-muted-foreground">
                              Insufficient reliable evidence was found in retrieved news sources to verify or refute this assertion.
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </Card>
          )}

          {/* ==================================================
              ADDITIONAL RETRIEVED SOURCES (Collapsible Explorer)
              ================================================== */}
          {hasFactCheckResult && result?.web_evidence && result.web_evidence.length > 0 && (
            <Card className="glass-panel p-5">
              <div
                onClick={() => setShowAdditionalSources(!showAdditionalSources)}
                className="flex items-center justify-between cursor-pointer"
              >
                <div className="flex items-center gap-2">
                  <Newspaper className="w-4 h-4 text-primary" />
                  <p className="text-xs uppercase tracking-widest font-semibold text-muted-foreground">
                    Retrieved Google News Sources ({result.web_evidence.length})
                  </p>
                </div>
                {showAdditionalSources ? (
                  <ChevronUp className="w-4 h-4 text-muted-foreground" />
                ) : (
                  <ChevronDown className="w-4 h-4 text-muted-foreground" />
                )}
              </div>

              {showAdditionalSources && (
                <div className="space-y-2.5 mt-4 pt-3 border-t border-border/30">
                  {result.web_evidence.map((source, idx) => {
                    const sourceUrl = source.article_url || source.google_news_url;
                    return (
                      <div
                        key={idx}
                        className="rounded-lg border border-border/40 bg-background/20 p-3 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2"
                      >
                        <div className="min-w-0">
                          <p className="font-semibold text-foreground truncate">
                            {source.title}
                          </p>
                          <p className="text-muted-foreground text-[11px]">
                            Publisher: {source.publisher || "News"} {source.published ? `· ${source.published}` : ""}
                          </p>
                        </div>
                        {sourceUrl && (
                          <a
                            href={sourceUrl}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 text-primary hover:underline shrink-0 text-[11px]"
                          >
                            <span>Open Link</span>
                            <ExternalLink className="w-3 h-3" />
                          </a>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </Card>
          )}

          {/* ==================================================
              ACTION BUTTONS
              ================================================== */}
          <div className="flex flex-col sm:flex-row items-center gap-3 pt-2">
            <Button
              onClick={analyzeText}
              disabled={isAnalyzing || !text.trim()}
              className="w-full sm:w-auto"
            >
              <RefreshCw className="w-4 h-4 mr-2" />
              Re-verify Text
            </Button>

            <Button
              variant="outline"
              onClick={clearText}
              className="w-full sm:w-auto"
            >
              <RotateCcw className="w-4 h-4 mr-2" />
              Verify Another Text
            </Button>
          </div>

        </div>
      )}

    </div>
  );
};
