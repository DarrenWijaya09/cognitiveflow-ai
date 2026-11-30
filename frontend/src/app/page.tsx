"use client";

import React, { useState, useEffect, useRef, useCallback } from "react";
import {
  BookOpen,
  FileText,
  Upload,
  Sparkles,
  Eye,
  AlertCircle,
  CheckCircle2,
  Sun,
  Moon,
  ListChecks,
  GitBranch,
  HelpCircle,
  Camera,
  CameraOff,
  Sliders,
  Edit3,
  RotateCcw,
  Award,
  BarChart3,
  X,
  Maximize2,
  Minimize2,
  Wand2,
  Activity,
  Check,
  ShieldCheck,
} from "lucide-react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ||
  "https://ilovesuichan-cognitiveflow-backend.hf.space/cf-api";

interface TelemetryStep {
  scroll_velocity: number;
  scroll_jerk: number;
  mouse_entropy: number;
  tab_switch_count: number;
  idle_duration: number;
  eye_aspect_ratio: number;
  head_yaw_deviation: number;
}

interface CognitivePrediction {
  state_id: number;
  state_label: string;
  focus_score: number;
  probabilities: Record<string, number>;
  intervention: string;
  message: string;
}

interface ConceptNode {
  id: string;
  label: string;
  full_text: string;
  section?: string;
  importance: number;
}

interface ConceptEdge {
  source: string;
  target: string;
  weight: number;
}

interface QuizItem {
  id: number;
  section_ref: string;
  question: string;
  options: string[];
  answer: string;
}

interface AdaptiveData {
  total_sentences_analyzed?: number;
  micro_chunks: string[];
  concept_graph: {
    nodes: ConceptNode[];
    edges: ConceptEdge[];
  };
  active_quizzes: QuizItem[];
}

const SAMPLE_TEXT = `Attention fragmentation in digital learning environments occurs when continuous streams of notifications, hyperlinks, and dense textual layouts repeatedly interrupt working memory consolidation. According to Cognitive Load Theory, human working memory possesses a strictly limited capacity when processing novel, complex information.

When learners encounter lengthy academic documents without structural scaffolding, intrinsic and extraneous cognitive loads compound rapidly, triggering erratic scrolling behaviors, frequent context switching across browser tabs, and premature mental fatigue. Furthermore, external smartphone distractions often induce prolonged downward head-pitch angles and visual disengagement even when browser scrolling remains stationary.

Adaptive user interfaces that fuse multimodal behavioral telemetry with privacy-preserving edge computer vision can mitigate information overload by dynamically restructuring dense prose into semantically coherent micro-chunks, visualizing conceptual relationships, and prompting active recall at critical moments of attentional decline.`;

export default function CognitiveFlowSpatialCanvas() {
  const [elapsedMinutes, setElapsedMinutes] = useState(1);
  const [darkMode, setDarkMode] = useState(false);
  const [articleText, setArticleText] = useState(SAMPLE_TEXT);
  const [isEditingText, setIsEditingText] = useState(false);
  const [docTitle, setDocTitle] = useState(
    "Cognitive Load & Attention Fragmentation",
  );
  const [customTitleDraft, setCustomTitleDraft] = useState("");
  const [docMeta, setDocMeta] = useState(
    "Ruang Baca Adaptif • Siap Dieksplorasi",
  );

  // Reading Progress Bar (0 - 100%)
  const [scrollProgress, setScrollProgress] = useState(0);

  const [isMonitoring, setIsMonitoring] = useState(true);
  const [researchMode, setResearchMode] = useState(false);
  const [spotlightMode, setSpotlightMode] = useState(true);
  const [focusedParaIdx, setFocusedParaIdx] = useState<number>(0);
  const [simplifiedParas, setSimplifiedParas] = useState<
    Record<number, string>
  >({});
  const [checkedChunks, setCheckedChunks] = useState<Record<number, boolean>>(
    {},
  );
  const [activeTab, setActiveTab] = useState<
    "read" | "summary" | "map" | "quiz"
  >("read");

  // Modal & Floating Overlays
  const [showWelcomeModal, setShowWelcomeModal] = useState(true);
  const [showTechModal, setShowTechModal] = useState(false);
  const [showReportModal, setShowReportModal] = useState(false);
  const [selectedGraphNode, setSelectedGraphNode] =
    useState<ConceptNode | null>(null);
  const [camExpanded, setCamExpanded] = useState(false);

  // Non-Camera Smart Idle Pulse Check
  const [showIdlePulseCheck, setShowIdlePulseCheck] = useState(false);
  const continuousIdleSecRef = useRef<number>(0);

  // State Prediksi AI & Sesi Analitik
  const [prediction, setPrediction] = useState<CognitivePrediction>({
    state_id: 0,
    state_label: "Deep Focus",
    focus_score: 95,
    probabilities: {
      "Deep Focus": 0.95,
      "Cognitive Overload": 0.03,
      "Attention Fragmentation": 0.02,
    },
    intervention: "NONE",
    message: "Ritme membaca stabil.",
  });
  const [focusHistory, setFocusHistory] = useState<number[]>([
    92, 94, 95, 93, 95,
  ]);
  const [stateLog, setStateLog] = useState<number[]>([0, 0, 0, 0, 0]);
  const sessionStartRef = useRef<number>(0);
  useEffect(() => {
    sessionStartRef.current = Date.now();
  }, []);
  const [adaptiveData, setAdaptiveData] = useState<AdaptiveData | null>(null);
  const [isAdapting, setIsAdapting] = useState(false);

  // State Kamera & Postur & Notifikasi Sistem
  const [webcamEnabled, setWebcamEnabled] = useState(false);
  const [systemNotice, setSystemNotice] = useState<string | null>(null);
  const [sensorStatusNote, setSensorStatusNote] = useState<string>(
    "Behavioral-Only (Sensor Ritme Baca & Interaksi)",
  );
  const [earValue, setEarValue] = useState(0.31);
  const [yawValue, setYawValue] = useState(4.5);
  const [pitchValue, setPitchValue] = useState(3.0);
  const [postureStatus, setPostureStatus] = useState<"ok" | "phone" | "away">(
    "ok",
  );

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const rafIdRef = useRef<number | null>(null);

  // State Kuis Pemahaman
  const [quizAnswers, setQuizAnswers] = useState<Record<number, string>>({});

  // Refs Telemetri
  const sequenceRef = useRef<TelemetryStep[]>([]);
  const metricsRef = useRef({
    scrollDistance: 0,
    lastScrollY: 0,
    lastScrollDir: 0,
    scrollDirectionChanges: 0,
    mousePoints: [] as { x: number; y: number }[],
    tabSwitches: 0,
    textSelections: 0,
    lastActivityTime: 0,
    idleAccumulatedMs: 0,
  });

  useEffect(() => {
    const now = Date.now();
    metricsRef.current.lastActivityTime = now;
    sessionStartRef.current = now;
  }, []);

  // Proses teks ke backend NLP
  const analyzeDocumentText = useCallback(async (textToProcess: string) => {
    if (!textToProcess || textToProcess.trim().length < 15) return;
    setIsAdapting(true);
    try {
      const res = await fetch(`${API_BASE_URL}/api/adapt-text`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "ngrok-skip-browser-warning": "true",
        },
        body: JSON.stringify({ text: textToProcess }),
      });
      if (res.ok) {
        const data: AdaptiveData = await res.json();
        setAdaptiveData(data);
        setQuizAnswers({});
        setSimplifiedParas({});
        setCheckedChunks({});
        if (data.concept_graph.nodes.length > 0) {
          setSelectedGraphNode(data.concept_graph.nodes[0]);
        }
      } else {
        setSystemNotice("Gagal memproses struktur teks pada server NLP.");
      }
    } catch (err) {
      console.error("NLP service error:", err);
      setSystemNotice(
        "Koneksi ke backend NLP terputus. Pastikan server berjalan.",
      );
    } finally {
      setIsAdapting(false);
    }
  }, []);

  useEffect(() => {
    analyzeDocumentText(SAMPLE_TEXT);
  }, [analyzeDocumentText]);

  // Ekstraksi Inti Paragraf Tunggal In-Situ (Extractive Keyword & Topic Scoring)
  const simplifySingleParagraph = (idx: number, rawPara: string) => {
    if (simplifiedParas[idx]) {
      const copy = { ...simplifiedParas };
      delete copy[idx];
      setSimplifiedParas(copy);
      return;
    }

    const protectedText = rawPara.replace(
      /\b(et al|Fig|Figs|Eq|Dr|Prof|Mr|Mrs|Ms|vs|e\.g|i\.e|dll|dsb|dkk|hlm|no|hal)\./gi,
      "$1<DOT>",
    );

    const sentences = protectedText
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.replace(/<DOT>/g, ".").trim())
      .filter((s) => s.length > 15);

    if (sentences.length <= 1) {
      const clauses = rawPara
        .split(/;|—|\s-\s/)
        .filter((c) => c.trim().length > 15);
      const summary = clauses.length > 1 ? `${clauses[0].trim()}.` : rawPara;
      setSimplifiedParas((prev) => ({
        ...prev,
        [idx]: `Inti Paragraf: ${summary}`,
      }));
      return;
    }

    const stopwords = new Set([
      "yang",
      "dan",
      "di",
      "ke",
      "dari",
      "pada",
      "dalam",
      "untuk",
      "dengan",
      "adalah",
      "ini",
      "itu",
      "atau",
      "juga",
      "akan",
      "oleh",
      "sebagai",
      "dapat",
      "lebih",
      "sangat",
      "karena",
      "namun",
      "tetapi",
      "sehingga",
      "the",
      "and",
      "of",
      "to",
      "in",
      "a",
      "is",
      "that",
      "for",
      "on",
      "with",
      "as",
      "are",
      "by",
      "this",
      "be",
      "or",
      "from",
      "at",
      "an",
      "which",
      "when",
    ]);

    const wordFreq: Record<string, number> = {};
    const allWords =
      rawPara.toLowerCase().match(/[a-z\u00C0-\u017F]{3,}/g) || [];
    allWords.forEach((w) => {
      if (!stopwords.has(w)) {
        wordFreq[w] = (wordFreq[w] || 0) + 1;
      }
    });

    const scored = sentences.map((sentence, sIdx) => {
      const words =
        sentence.toLowerCase().match(/[a-z\u00C0-\u017F]{3,}/g) || [];
      const contentWords = words.filter((w) => !stopwords.has(w));
      const keywordScore =
        contentWords.reduce((sum, w) => sum + (wordFreq[w] || 0), 0) /
        Math.max(contentWords.length, 1);

      const positionBonus =
        sIdx === 0 ? 1.35 : sIdx === sentences.length - 1 ? 1.15 : 1.0;
      const lengthPenalty = sentence.length < 35 ? 0.5 : 1.0;

      return {
        sentence,
        sIdx,
        score: keywordScore * positionBonus * lengthPenalty,
      };
    });

    const takeCount = sentences.length >= 4 ? 2 : 1;
    const topSentences = [...scored]
      .sort((a, b) => b.score - a.score)
      .slice(0, takeCount)
      .sort((a, b) => a.sIdx - b.sIdx)
      .map((item) => item.sentence)
      .join(" ");

    setSimplifiedParas((prev) => ({
      ...prev,
      [idx]: `Inti Paragraf: ${topSentences}`,
    }));
  };

  // Aktivasi / Nonaktifkan Webcam Lokal (MediaPipe - Mobile & Desktop Friendly)
  const toggleWebcam = async () => {
    if (webcamEnabled) {
      if (rafIdRef.current) cancelAnimationFrame(rafIdRef.current);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      setWebcamEnabled(false);
      setPostureStatus("ok");
      setSensorStatusNote("Behavioral-Only (Sensor Ritme Baca & Interaksi)");
      return;
    }

    setSystemNotice(null);
    try {
      const rawStream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });

      const activeTrack = rawStream.getVideoTracks()[0];
      let finalStream = rawStream;

      if (
        activeTrack &&
        /obs|virtual|droidcam|iriun/i.test(activeTrack.label)
      ) {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const physicalCam = devices.find(
          (d) =>
            d.kind === "videoinput" &&
            !/obs|virtual|droidcam|iriun/i.test(d.label),
        );
        if (physicalCam) {
          rawStream.getTracks().forEach((t) => t.stop());
          finalStream = await navigator.mediaDevices.getUserMedia({
            video: {
              deviceId: { exact: physicalCam.deviceId },
              width: 640,
              height: 480,
            },
            audio: false,
          });
        }
      }

      streamRef.current = finalStream;
      setWebcamEnabled(true);
      setSensorStatusNote("Multimodal (Sensor Perilaku + Edge Vision)");
      setShowIdlePulseCheck(false);

      if (!faceLandmarkerRef.current) {
        const filesetResolver = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
        );
        try {
          faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(
            filesetResolver,
            {
              baseOptions: {
                modelAssetPath:
                  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                delegate: "GPU",
              },
              runningMode: "VIDEO",
              numFaces: 1,
            },
          );
        } catch {
          faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(
            filesetResolver,
            {
              baseOptions: {
                modelAssetPath:
                  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                delegate: "CPU",
              },
              runningMode: "VIDEO",
              numFaces: 1,
            },
          );
        }
      }
    } catch {
      setSystemNotice(
        "Mode Sensor Perilaku Aktif (Kamera tidak terdeteksi — analisis fokus berjalan melalui ritme scroll & interaksi).",
      );
      setSensorStatusNote("Behavioral-Only (Kamera tidak tersedia)");
      setWebcamEnabled(false);
    }
  };

  useEffect(() => {
    if (!webcamEnabled || !videoRef.current || !streamRef.current) return;

    const videoEl = videoRef.current;
    videoEl.srcObject = streamRef.current;
    videoEl.onloadedmetadata = () => {
      videoEl.play().catch((e) => console.error("Video play error:", e));
    };

    const detectLoop = () => {
      if (videoEl && faceLandmarkerRef.current && videoEl.readyState >= 2) {
        try {
          const results = faceLandmarkerRef.current.detectForVideo(
            videoEl,
            performance.now(),
          );

          if (results.faceLandmarks && results.faceLandmarks.length > 0) {
            const lm = results.faceLandmarks[0];
            const vertDist = Math.hypot(
              lm[159].x - lm[145].x,
              lm[159].y - lm[145].y,
            );
            const horizDist = Math.hypot(
              lm[33].x - lm[133].x,
              lm[33].y - lm[133].y,
            );
            const computedEar = Number(
              Math.min(
                Math.max((vertDist / (horizDist || 0.01)) * 1.15, 0.14),
                0.38,
              ).toFixed(2),
            );

            const nose = lm[1];
            const leftCheek = lm[234];
            const rightCheek = lm[454];
            const forehead = lm[10];
            const chin = lm[152];

            const faceCenterX = (leftCheek.x + rightCheek.x) / 2;
            const faceWidth = Math.abs(rightCheek.x - leftCheek.x) || 0.1;
            const yawDeg = Math.abs(((nose.x - faceCenterX) / faceWidth) * 90);

            const faceCenterY = (forehead.y + chin.y) / 2;
            const faceHeight = Math.abs(chin.y - forehead.y) || 0.1;
            const pitchDownDeg = Math.max(
              0,
              ((nose.y - faceCenterY) / faceHeight) * 110,
            );

            setEarValue(computedEar);
            setYawValue(Number(yawDeg.toFixed(1)));
            setPitchValue(Number(pitchDownDeg.toFixed(1)));

            if (pitchDownDeg > 18) {
              setPostureStatus("phone");
            } else if (yawDeg > 20) {
              setPostureStatus("away");
            } else {
              setPostureStatus("ok");
            }
          } else {
            setYawValue(35.0);
            setPostureStatus("away");
          }
        } catch (error) {
          console.error("FaceLandmarker detection error:", error);
        }
      }
      rafIdRef.current = requestAnimationFrame(detectLoop);
    };

    detectLoop();

    return () => {
      if (rafIdRef.current) cancelAnimationFrame(rafIdRef.current);
    };
  }, [webcamEnabled]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  // Pelacakan Interaksi Halaman (Mouse + Touch), Seleksi Teks & Reading Progress Bar
  useEffect(() => {
    const resetIdle = () => {
      metricsRef.current.lastActivityTime = Date.now();
      continuousIdleSecRef.current = 0;
    };

    const handleScroll = () => {
      const currentY = window.scrollY;
      const docHeight =
        document.documentElement.scrollHeight - window.innerHeight;
      if (docHeight > 0) {
        setScrollProgress(
          Math.min(100, Math.max(0, Math.round((currentY / docHeight) * 100))),
        );
      }

      const deltaY = currentY - metricsRef.current.lastScrollY;
      const dir = deltaY > 0 ? 1 : deltaY < 0 ? -1 : 0;

      if (
        dir !== 0 &&
        metricsRef.current.lastScrollDir !== 0 &&
        dir !== metricsRef.current.lastScrollDir
      ) {
        metricsRef.current.scrollDirectionChanges += 1;
      }

      metricsRef.current.scrollDistance += Math.abs(deltaY);
      metricsRef.current.lastScrollY = currentY;
      metricsRef.current.lastScrollDir = dir;
      resetIdle();
    };

    const recordPointer = (x: number, y: number) => {
      const now = Date.now();
      const idleGap = now - metricsRef.current.lastActivityTime;
      if (idleGap > 1000) {
        metricsRef.current.idleAccumulatedMs += Math.min(idleGap, 5000);
      }
      resetIdle();
      if (metricsRef.current.mousePoints.length < 50) {
        metricsRef.current.mousePoints.push({ x, y });
      }
    };

    const handleMouseMove = (e: MouseEvent) => {
      recordPointer(e.clientX, e.clientY);
    };

    const handleTouchMove = (e: TouchEvent) => {
      if (e.touches.length > 0) {
        recordPointer(e.touches[0].clientX, e.touches[0].clientY);
      }
    };

    const handleSelection = () => {
      const sel = window.getSelection()?.toString().trim();
      if (sel && sel.length > 3) {
        metricsRef.current.textSelections += 1;
        resetIdle();
      }
    };

    const handleVisibilityChange = () => {
      if (document.hidden && !researchMode) {
        metricsRef.current.tabSwitches += 1;
      }
    };

    window.addEventListener("scroll", handleScroll, { passive: true });
    window.addEventListener("mousemove", handleMouseMove, { passive: true });
    window.addEventListener("touchmove", handleTouchMove, { passive: true });
    window.addEventListener("touchstart", resetIdle, { passive: true });
    document.addEventListener("mouseup", handleSelection);
    document.addEventListener("visibilitychange", handleVisibilityChange);

    return () => {
      window.removeEventListener("scroll", handleScroll);
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("touchmove", handleTouchMove);
      window.removeEventListener("touchstart", resetIdle);
      document.removeEventListener("mouseup", handleSelection);
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [researchMode]);

  const computeMouseEntropy = (points: { x: number; y: number }[]) => {
    if (points.length < 3) return 0.15;
    let totalPath = 0;
    for (let i = 1; i < points.length; i++) {
      totalPath += Math.hypot(
        points[i].x - points[i - 1].x,
        points[i].y - points[i - 1].y,
      );
    }
    const directDist = Math.hypot(
      points[points.length - 1].x - points[0].x,
      points[points.length - 1].y - points[0].y,
    );
    if (totalPath === 0) return 0.15;
    return Number(
      Math.min(
        Math.max(1 - Math.min(directDist / totalPath, 1), 0.05),
        0.99,
      ).toFixed(3),
    );
  };

  // Hitung batas waktu diam wajar sesuai panjang teks (35s - 75s)
  const dynamicIdleThreshold = Math.max(
    35,
    Math.min(Math.round(articleText.split(/\s+/).length / 4), 75),
  );

  // Kirim Telemetri ke Backend AI
  const sendTelemetryWindow = useCallback(
    async (customStep?: TelemetryStep) => {
      const m = metricsRef.current;
      const now = Date.now();
      const currentIdle = Math.min(
        (now - m.lastActivityTime + m.idleAccumulatedMs) / 1000,
        5.0,
      );

      if (
        !webcamEnabled &&
        currentIdle >= 4.5 &&
        m.scrollDistance === 0 &&
        m.textSelections === 0
      ) {
        continuousIdleSecRef.current += 5;
        if (continuousIdleSecRef.current >= dynamicIdleThreshold) {
          setShowIdlePulseCheck(true);
        }
      } else {
        continuousIdleSecRef.current = 0;
      }

      const isNonCamUnresponsive =
        !webcamEnabled &&
        continuousIdleSecRef.current >= dynamicIdleThreshold + 10;
      const effectiveHeadDeviation = isNonCamUnresponsive
        ? 24.0
        : Number(
            Math.min(Math.max(yawValue, pitchValue * 1.25), 45).toFixed(1),
          );
      const isLookingAtPhone =
        (webcamEnabled && pitchValue > 18) || isNonCamUnresponsive;

      const step: TelemetryStep = customStep || {
        scroll_velocity: isLookingAtPhone
          ? 450
          : Number((m.scrollDistance / 5.0).toFixed(2)),
        scroll_jerk: isLookingAtPhone
          ? 4.1
          : Number((m.scrollDirectionChanges * 0.85).toFixed(2)),
        mouse_entropy: isLookingAtPhone
          ? 0.78
          : computeMouseEntropy(m.mousePoints),
        tab_switch_count: m.tabSwitches,
        idle_duration: isLookingAtPhone ? 0.4 : Number(currentIdle.toFixed(2)),
        eye_aspect_ratio: earValue,
        head_yaw_deviation: effectiveHeadDeviation,
      };

      m.scrollDistance = 0;
      m.scrollDirectionChanges = 0;
      m.mousePoints = [];
      m.tabSwitches = 0;
      m.textSelections = 0;
      m.idleAccumulatedMs = 0;

      sequenceRef.current = [...sequenceRef.current.slice(-11), step];

      try {
        const res = await fetch(`${API_BASE_URL}/api/predict-cognitive`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "ngrok-skip-browser-warning": "true",
          },
          body: JSON.stringify({ sequence: sequenceRef.current }),
        });
        if (res.ok) {
          const pred: CognitivePrediction = await res.json();
          setPrediction(pred);
          setFocusHistory((prev) => [...prev.slice(-19), pred.focus_score]);
          setStateLog((prev) => [...prev, pred.state_id]);
        }
      } catch (err) {
        console.error("Inference error:", err);
      }
    },
    [earValue, yawValue, pitchValue, webcamEnabled, dynamicIdleThreshold],
  );

  useEffect(() => {
    if (!isMonitoring) return;
    const interval = setInterval(() => {
      sendTelemetryWindow();
    }, 5000);
    return () => clearInterval(interval);
  }, [isMonitoring, sendTelemetryWindow]);

  const resetSessionAnalytics = () => {
    setStateLog([]);
    setFocusHistory([]);
    sessionStartRef.current = Date.now();
    setElapsedMinutes(1);
  };

  // Konfirmasi pengguna kembali fokus TANPA menghapus riwayat Laporan Sesi atau mengubah sensor kamera asli
  const acknowledgeFocus = async () => {
    continuousIdleSecRef.current = 0;
    metricsRef.current.lastActivityTime = Date.now();
    setShowIdlePulseCheck(false);
    const calmStep: TelemetryStep = {
      scroll_velocity: 130,
      scroll_jerk: 0.4,
      mouse_entropy: 0.22,
      tab_switch_count: 0,
      idle_duration: 2.3,
      eye_aspect_ratio: earValue,
      head_yaw_deviation: Number(
        Math.min(Math.max(yawValue, pitchValue * 1.25), 45).toFixed(1),
      ),
    };
    sequenceRef.current = Array(12).fill(calmStep);
    await sendTelemetryWindow(calmStep);
  };

  const runDemoPreset = async (mode: "focus" | "overload" | "fragmented") => {
    sequenceRef.current = [];
    resetSessionAnalytics();
    continuousIdleSecRef.current = 0;
    setShowIdlePulseCheck(false);
    let presetStep: TelemetryStep;
    if (mode === "focus") {
      setEarValue(0.32);
      setYawValue(4.0);
      setPitchValue(2.0);
      presetStep = {
        scroll_velocity: 130,
        scroll_jerk: 0.4,
        mouse_entropy: 0.22,
        tab_switch_count: 0,
        idle_duration: 2.3,
        eye_aspect_ratio: 0.32,
        head_yaw_deviation: 4.0,
      };
    } else if (mode === "overload") {
      setEarValue(0.2);
      setYawValue(13.5);
      setPitchValue(8.0);
      presetStep = {
        scroll_velocity: 35,
        scroll_jerk: 1.8,
        mouse_entropy: 0.16,
        tab_switch_count: 0,
        idle_duration: 4.4,
        eye_aspect_ratio: 0.2,
        head_yaw_deviation: 13.5,
      };
    } else {
      setEarValue(0.28);
      setYawValue(26.0);
      setPitchValue(22.0);
      presetStep = {
        scroll_velocity: 620,
        scroll_jerk: 4.8,
        mouse_entropy: 0.84,
        tab_switch_count: 2,
        idle_duration: 0.5,
        eye_aspect_ratio: 0.28,
        head_yaw_deviation: 26.0,
      };
    }
    for (let i = 0; i < 12; i++) {
      sequenceRef.current.push(presetStep);
    }
    await sendTelemetryWindow(presetStep);
  };

  const handlePdfUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsAdapting(true);
    setSystemNotice(null);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE_URL}/api/upload-pdf`, {
        method: "POST",
        headers: {
          "ngrok-skip-browser-warning": "true",
        },
        body: formData,
      });
      if (res.ok) {
        const data = await res.json();
        setDocTitle(data.filename.replace(/\.pdf$/i, ""));
        setDocMeta(`${data.word_count.toLocaleString()} kata • Dokumen PDF`);
        setArticleText(data.raw_text);
        setAdaptiveData(data.adaptive_data);
        setQuizAnswers({});
        setSimplifiedParas({});
        setCheckedChunks({});
        setFocusedParaIdx(0);
        setScrollProgress(0);
        setIsEditingText(false);
        setActiveTab("read");
      } else {
        const errData = await res
          .json()
          .catch(() => ({ detail: "File PDF tidak valid atau terkunci." }));
        setSystemNotice(
          `Upload PDF gagal: ${errData.detail || "Pastikan PDF berisi teks."}`,
        );
      }
    } catch (err) {
      console.error("PDF upload error:", err);
      setSystemNotice("Gagal mengunggah PDF. Periksa koneksi ke backend.");
    } finally {
      setIsAdapting(false);
      e.target.value = "";
    }
  };

  // Handler tombol Edit / Selesai Edit dengan auto-update judul dokumen
  const handleToggleEditText = () => {
    if (isEditingText) {
      const trimmed = articleText.trim();
      if (trimmed.length > 0) {
        const explicitTitle = customTitleDraft.trim();
        if (explicitTitle) {
          setDocTitle(explicitTitle);
        } else {
          const firstSentence = trimmed.split(/\n|[.!?]/)[0].trim();
          const autoTitle =
            firstSentence.length > 60
              ? `${firstSentence.slice(0, 57)}...`
              : firstSentence || "Materi Bacaan Kustom";
          setDocTitle(autoTitle);
        }
        setDocMeta(`${trimmed.split(/\s+/).length} kata • Teks Kustom`);
        analyzeDocumentText(trimmed);
      }
      setIsEditingText(false);
    } else {
      setCustomTitleDraft(docTitle);
      setIsEditingText(true);
    }
  };

  // Ambient Background Aura berdasarkan kondisi kognitif
  const ambientGradient =
    prediction.state_id === 0
      ? darkMode
        ? "from-emerald-950/30 via-[#0D0F14] to-[#0D0F14]"
        : "from-emerald-50/70 via-[#FAF9F6] to-[#FAF9F6]"
      : prediction.state_id === 1
        ? darkMode
          ? "from-amber-950/35 via-[#0D0F14] to-[#0D0F14]"
          : "from-amber-50/80 via-[#FAF9F6] to-[#FAF9F6]"
        : darkMode
          ? "from-rose-950/35 via-[#0D0F14] to-[#0D0F14]"
          : "from-rose-50/80 via-[#FAF9F6] to-[#FAF9F6]";

  const statusPill =
    prediction.state_id === 0
      ? {
          label: "Fokus Terjaga",
          color: "text-emerald-600 dark:text-emerald-400",
          dot: "bg-emerald-500",
        }
      : prediction.state_id === 1
        ? {
            label: "Mulai Lelah",
            color: "text-amber-600 dark:text-amber-400",
            dot: "bg-amber-500",
          }
        : {
            label: "Perhatian Terpecah",
            color: "text-rose-600 dark:text-rose-400",
            dot: "bg-rose-500",
          };

  const paragraphs = articleText
    .split(/\n\s*\n+/)
    .map((p) => p.replace(/\s*\n\s*/g, " ").trim())
    .filter((p) => p.length > 0);

  const totalChunks = adaptiveData?.micro_chunks?.length || 0;
  const completedChunksCount =
    Object.values(checkedChunks).filter(Boolean).length;

  const totalQuizzes = adaptiveData?.active_quizzes?.length || 0;
  const correctCount =
    adaptiveData?.active_quizzes?.filter((q) => quizAnswers[q.id] === q.answer)
      .length || 0;

  // Statistik Laporan Sesi
  const totalSamples = Math.max(stateLog.length, 1);
  const focusPercent = Math.round(
    (stateLog.filter((s) => s === 0).length / totalSamples) * 100,
  );
  const avgFocusScore = Math.round(
    focusHistory.reduce((a, b) => a + b, 0) / Math.max(focusHistory.length, 1),
  );
  useEffect(() => {
    const updateElapsedMinutes = () => {
      const elapsed = Math.max(
        1,
        Math.round((Date.now() - sessionStartRef.current) / 60000),
      );
      setElapsedMinutes(elapsed);
    };

    updateElapsedMinutes();
    const intervalId = window.setInterval(updateElapsedMinutes, 10000);
    return () => window.clearInterval(intervalId);
  }, []);

  return (
    <div
      className={`min-h-screen overflow-x-hidden bg-gradient-to-b ${ambientGradient} transition-colors duration-700 ${darkMode ? "text-zinc-100" : "text-zinc-900"} pb-36`}
    >
      {/* Reading Progress Bar 2px di Tepi Atas Layar */}
      <div className="fixed top-0 left-0 right-0 h-[2.5px] z-50 bg-transparent">
        <div
          className="h-full bg-gradient-to-r from-indigo-500 via-violet-500 to-emerald-500 transition-all duration-200"
          style={{ width: `${scrollProgress}%` }}
        />
      </div>

      {/* Ultra-Minimalist Floating Header */}
      <header className="max-w-4xl mx-auto px-4 sm:px-6 pt-4 sm:pt-6 pb-3 sm:pb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-indigo-600 to-violet-500 text-white flex items-center justify-center font-bold text-xs shadow-sm shrink-0">
            CF
          </div>
          <div className="flex flex-col sm:flex-row sm:items-center min-w-0">
            <span className="font-semibold text-sm tracking-tight truncate">
              CognitiveFlow
            </span>
            <span className="hidden sm:inline mx-2 text-zinc-400">·</span>
            <span
              className={`inline-flex items-center gap-1.5 text-[11px] sm:text-xs font-medium ${statusPill.color}`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full animate-pulse shrink-0 ${statusPill.dot}`}
              />
              <span className="truncate">
                {statusPill.label} ({Math.round(prediction.focus_score)}%)
              </span>
            </span>
          </div>
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
          <button
            onClick={() => setShowWelcomeModal(true)}
            className={`p-2 rounded-full transition ${
              darkMode
                ? "bg-zinc-800/80 hover:bg-zinc-800 text-indigo-400"
                : "bg-white/80 hover:bg-white text-indigo-600 shadow-sm border border-zinc-200/70"
            }`}
            title="Panduan Penggunaan"
            aria-label="Panduan Penggunaan"
          >
            <HelpCircle className="w-3.5 h-3.5" />
          </button>

          <button
            onClick={() => setShowReportModal(true)}
            className={`px-2.5 sm:px-3 py-1.5 rounded-full text-xs font-medium transition flex items-center gap-1.5 ${
              darkMode
                ? "bg-zinc-800/80 hover:bg-zinc-800 text-zinc-200"
                : "bg-white/80 hover:bg-white text-zinc-700 shadow-sm border border-zinc-200/70"
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5 text-indigo-500 shrink-0" />
            <span>Laporan</span>
            <span className="hidden sm:inline">Sesi</span>
          </button>

          <button
            onClick={() => setDarkMode(!darkMode)}
            className={`p-2 rounded-full transition ${
              darkMode
                ? "bg-zinc-800/80 hover:bg-zinc-800 text-zinc-300"
                : "bg-white/80 hover:bg-white text-zinc-600 shadow-sm border border-zinc-200/70"
            }`}
            aria-label="Tema"
          >
            {darkMode ? (
              <Sun className="w-3.5 h-3.5 text-amber-400" />
            ) : (
              <Moon className="w-3.5 h-3.5" />
            )}
          </button>
        </div>
      </header>

      {/* Non-Camera Idle Pulse Check Banner */}
      {showIdlePulseCheck && !webcamEnabled && (
        <div className="max-w-2xl mx-auto px-4 sm:px-6 mb-4">
          <div
            className={`p-3.5 rounded-2xl border flex flex-col sm:flex-row sm:items-center justify-between gap-3 shadow-sm ${
              darkMode
                ? "bg-indigo-950/60 border-indigo-500/30 text-indigo-200"
                : "bg-indigo-50 border-indigo-200 text-indigo-950"
            }`}
          >
            <div className="flex items-start sm:items-center gap-2.5 text-xs">
              <Activity className="w-4 h-4 text-indigo-500 shrink-0 mt-0.5 sm:mt-0" />
              <span>
                Tidak ada aktivitas baca terdeteksi selama{" "}
                {dynamicIdleThreshold} detik. Masih menyimak materi?
              </span>
            </div>
            <button
              onClick={acknowledgeFocus}
              className="self-end sm:self-auto px-3.5 py-1.5 rounded-full bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 shrink-0"
            >
              Ya, Lanjut Baca
            </button>
          </div>
        </div>
      )}

      {/* Adaptive Intervention Gentle Pill */}
      {prediction.state_id !== 0 && (
        <div className="max-w-2xl mx-auto px-4 sm:px-6 mb-5 sm:mb-6">
          <div
            className={`p-3.5 sm:p-4 rounded-2xl backdrop-blur-md border flex flex-col sm:flex-row sm:items-center justify-between gap-3 sm:gap-4 ${
              darkMode
                ? "bg-amber-500/10 border-amber-500/25 text-amber-200"
                : "bg-amber-50/90 border-amber-200 text-amber-950"
            }`}
          >
            <div className="flex items-start sm:items-center gap-2.5 sm:gap-3 text-xs sm:text-sm">
              <AlertCircle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5 sm:mt-0" />
              <span>
                <b>{statusPill.label}:</b> Coba beralih ke tab <b>Intisari</b>{" "}
                atau klik <b>Tampilkan Inti Paragraf</b> agar bacaan lebih
                ringan dicerna.
              </span>
            </div>
            <div className="flex items-center justify-end gap-2 shrink-0">
              {activeTab === "read" && (
                <button
                  onClick={() => setActiveTab("summary")}
                  className="px-3 py-1.5 rounded-full bg-amber-500 text-white text-xs font-medium hover:bg-amber-600"
                >
                  Lihat Intisari
                </button>
              )}
              <button
                onClick={acknowledgeFocus}
                className="px-2.5 py-1.5 rounded-full text-xs underline opacity-75 hover:opacity-100"
              >
                Reset
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Borderless Editorial Reading Canvas */}
      <main className="max-w-3xl mx-auto px-4 sm:px-6 pt-2 sm:pt-4">
        <div className="mb-7 sm:mb-10">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 mb-3">
            <span className="text-[11px] sm:text-xs font-medium tracking-wide uppercase text-indigo-600 dark:text-indigo-400">
              {docMeta}
            </span>
            <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
              <label className="cursor-pointer px-3 py-1.5 rounded-full text-xs font-medium bg-indigo-600 text-white hover:bg-indigo-700 transition flex items-center gap-1.5 shadow-sm">
                <Upload className="w-3 h-3" />
                <span>Unggah PDF</span>
                <input
                  type="file"
                  accept=".pdf"
                  onChange={handlePdfUpload}
                  className="hidden"
                />
              </label>

              {activeTab === "read" && (
                <>
                  <button
                    onClick={() => setSpotlightMode(!spotlightMode)}
                    className={`px-2.5 py-1.5 rounded-full text-xs transition ${
                      spotlightMode
                        ? "bg-indigo-600/10 text-indigo-600 dark:text-indigo-400 font-medium"
                        : "text-zinc-500 hover:text-zinc-700"
                    }`}
                  >
                    {spotlightMode ? "Spotlight: On" : "Spotlight: Off"}
                  </button>
                  <button
                    onClick={handleToggleEditText}
                    className={`px-3 py-1.5 rounded-full text-xs flex items-center gap-1 transition ${
                      isEditingText
                        ? "bg-emerald-600 text-white font-medium hover:bg-emerald-700"
                        : "text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200"
                    }`}
                  >
                    <Edit3 className="w-3 h-3" />
                    {isEditingText ? "Selesai Edit" : "Edit Teks"}
                  </button>
                </>
              )}
            </div>
          </div>

          <h1 className="text-xl sm:text-4xl font-bold tracking-tight leading-snug sm:leading-tight">
            {docTitle}
          </h1>
        </div>

        {isAdapting ? (
          <div className="py-20 sm:py-24 text-center space-y-3 text-zinc-400">
            <Sparkles className="w-7 h-7 mx-auto animate-spin text-indigo-500" />
            <p className="text-sm">
              Menyusun ulang struktur kognitif dokumen...
            </p>
          </div>
        ) : (
          <>
            {/* MODE 1: BACA DOKUMEN */}
            {activeTab === "read" && (
              <div>
                {isEditingText ? (
                  <div className="space-y-3">
                    <div>
                      <label className="block text-xs font-medium text-zinc-500 mb-1">
                        Judul Dokumen (opsional — otomatis mengikuti kalimat
                        pertama jika dikosongkan)
                      </label>
                      <input
                        type="text"
                        value={customTitleDraft}
                        onChange={(e) => setCustomTitleDraft(e.target.value)}
                        placeholder="Masukkan judul dokumen..."
                        className={`w-full px-4 py-2.5 rounded-xl border text-sm font-medium focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
                          darkMode
                            ? "bg-zinc-900/90 border-zinc-800 text-zinc-100"
                            : "bg-white border-zinc-200 text-zinc-900"
                        }`}
                      />
                    </div>
                    <textarea
                      value={articleText}
                      onChange={(e) => {
                        const val = e.target.value;
                        setArticleText(val);
                        const firstLine = val
                          .trim()
                          .split(/\n|[.!?]/)[0]
                          .trim();
                        if (firstLine) {
                          setCustomTitleDraft(
                            firstLine.length > 60
                              ? `${firstLine.slice(0, 57)}...`
                              : firstLine,
                          );
                        }
                      }}
                      rows={12}
                      className={`w-full p-4 sm:p-5 rounded-2xl border text-sm sm:text-base leading-relaxed focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
                        darkMode
                          ? "bg-zinc-900/90 border-zinc-800 text-zinc-100"
                          : "bg-white border-zinc-200 text-zinc-900"
                      }`}
                      placeholder="Tempelkan materi bacaan di sini..."
                    />
                  </div>
                ) : (
                  <div className="space-y-6 sm:space-y-7">
                    {paragraphs.map((para, idx) => {
                      if (para.startsWith("## ")) {
                        return (
                          <h2
                            key={idx}
                            className={`pt-4 pb-1 text-lg sm:text-xl font-bold tracking-tight border-b ${
                              darkMode
                                ? "text-indigo-300 border-zinc-800"
                                : "text-indigo-950 border-zinc-200/80"
                            }`}
                          >
                            {para.replace(/^##\s+/, "")}
                          </h2>
                        );
                      }

                      const isFocused = focusedParaIdx === idx;
                      const isDimmed = spotlightMode && !isFocused;
                      const simplified = simplifiedParas[idx];

                      return (
                        <div
                          key={idx}
                          onClick={() => setFocusedParaIdx(idx)}
                          className={`group relative rounded-2xl transition-all duration-300 cursor-pointer ${
                            isDimmed
                              ? "opacity-50 hover:opacity-90"
                              : "opacity-100"
                          }`}
                        >
                          <p
                            className={`text-[15.5px] sm:text-[18px] leading-[1.85] sm:leading-[1.9] text-justify sm:text-left font-normal ${
                              darkMode ? "text-zinc-200" : "text-zinc-800"
                            }`}
                          >
                            {simplified || para}
                          </p>

                          <div
                            className={`mt-2 flex flex-wrap items-center gap-3 transition-opacity ${
                              isFocused
                                ? "opacity-100"
                                : "opacity-80 sm:opacity-0 sm:group-hover:opacity-100"
                            }`}
                          >
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                simplifySingleParagraph(idx, para);
                              }}
                              className="inline-flex items-center gap-1.5 py-1 text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:underline"
                            >
                              <Wand2 className="w-3 h-3" />
                              {simplified
                                ? "Tampilkan Paragraf Penuh"
                                : "Tampilkan Inti Paragraf"}
                            </button>
                            <span className="text-[11px] text-zinc-400">
                              Bagian {idx + 1}/{paragraphs.length}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* MODE 2: INTISARI */}
            {activeTab === "summary" && (
              <div className="space-y-3.5 sm:space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4 sm:mb-6">
                  <p className="text-xs sm:text-sm text-zinc-500">
                    Ketuk nomor poin untuk menandai bagian yang sudah Anda
                    pahami:
                  </p>
                  {totalChunks > 0 && (
                    <span className="px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 shrink-0">
                      {completedChunksCount} / {totalChunks} dipahami
                    </span>
                  )}
                </div>
                {adaptiveData?.micro_chunks.map((chunk, idx) => {
                  const isDone = !!checkedChunks[idx];
                  return (
                    <div
                      key={idx}
                      onClick={() =>
                        setCheckedChunks((prev) => ({
                          ...prev,
                          [idx]: !prev[idx],
                        }))
                      }
                      className={`p-4 sm:p-5 rounded-2xl transition flex gap-3 sm:gap-4 items-start cursor-pointer ${
                        isDone
                          ? darkMode
                            ? "bg-emerald-950/20 border border-emerald-500/20 opacity-75"
                            : "bg-emerald-50/50 border border-emerald-200/70 opacity-80"
                          : darkMode
                            ? "bg-white/[0.03] hover:bg-white/[0.06]"
                            : "bg-white shadow-sm border border-zinc-100 hover:border-indigo-200"
                      }`}
                    >
                      <button
                        type="button"
                        className={`w-7 h-7 rounded-full text-xs font-bold flex items-center justify-center shrink-0 mt-0.5 transition ${
                          isDone
                            ? "bg-emerald-500 text-white"
                            : "bg-indigo-600/15 text-indigo-600 dark:text-indigo-400"
                        }`}
                      >
                        {isDone ? <Check className="w-3.5 h-3.5" /> : idx + 1}
                      </button>
                      <p
                        className={`text-[15px] sm:text-[16px] leading-relaxed ${isDone ? "line-through decoration-emerald-500/50" : ""}`}
                      >
                        {chunk}
                      </p>
                    </div>
                  );
                })}
              </div>
            )}

            {/* MODE 3: INTERACTIVE SVG CONCEPT GRAPH */}
            {activeTab === "map" && adaptiveData && (
              <div className="space-y-4 sm:space-y-6">
                <p className="text-xs sm:text-sm text-zinc-500">
                  Ketuk simpul (<i>node</i>) pada peta visual di bawah untuk
                  menelusuri hubungan konsep (geser menyamping pada layar HP):
                </p>

                {(() => {
                  const nodes = adaptiveData.concept_graph.nodes;
                  const cols = 3;
                  const rows = Math.ceil(nodes.length / cols);
                  const svgHeight = Math.max(220, rows * 115 + 40);
                  const getPos = (i: number) => {
                    const row = Math.floor(i / cols);
                    const colInRow = i % cols;
                    const col = row % 2 === 0 ? colInRow : cols - 1 - colInRow;
                    return {
                      x: 130 + col * 220,
                      y: 65 + row * 115,
                    };
                  };

                  return (
                    <div
                      className={`relative w-full rounded-2xl sm:rounded-3xl border overflow-x-auto ${
                        darkMode
                          ? "bg-zinc-900/60 border-zinc-800"
                          : "bg-white border-zinc-200/80 shadow-sm"
                      }`}
                    >
                      <svg
                        viewBox={`0 0 700 ${svgHeight}`}
                        className="min-w-[540px] w-full h-auto"
                      >
                        {nodes.map((_, i) => {
                          if (i === nodes.length - 1) return null;
                          const p1 = getPos(i);
                          const p2 = getPos(i + 1);
                          return (
                            <path
                              key={`line-${i}`}
                              d={`M ${p1.x} ${p1.y} C ${(p1.x + p2.x) / 2} ${p1.y}, ${(p1.x + p2.x) / 2} ${p2.y}, ${p2.x} ${p2.y}`}
                              fill="none"
                              stroke={darkMode ? "#6366F1" : "#4F46E5"}
                              strokeOpacity="0.35"
                              strokeWidth="2.5"
                              strokeDasharray="5 5"
                            />
                          );
                        })}

                        {nodes.map((node, i) => {
                          const { x: cx, y: cy } = getPos(i);
                          const isSelected = selectedGraphNode?.id === node.id;
                          return (
                            <g
                              key={node.id}
                              onClick={() => setSelectedGraphNode(node)}
                              className="cursor-pointer"
                            >
                              <circle
                                cx={cx}
                                cy={cy}
                                r={isSelected ? 24 : 19}
                                fill={
                                  isSelected
                                    ? "#4F46E5"
                                    : darkMode
                                      ? "#1E293B"
                                      : "#EEF2FF"
                                }
                                stroke="#6366F1"
                                strokeWidth={isSelected ? 3 : 2}
                              />
                              <text
                                x={cx}
                                y={cy + 4}
                                textAnchor="middle"
                                fontSize="11"
                                fontWeight="bold"
                                fill={
                                  isSelected
                                    ? "#FFFFFF"
                                    : darkMode
                                      ? "#E2E8F0"
                                      : "#3730A3"
                                }
                              >
                                #{i + 1}
                              </text>
                              <text
                                x={cx}
                                y={cy + 36}
                                textAnchor="middle"
                                fontSize="11"
                                fontWeight="600"
                                fill={darkMode ? "#CBD5E1" : "#334155"}
                              >
                                {node.label.length > 22
                                  ? `${node.label.slice(0, 20)}…`
                                  : node.label}
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                    </div>
                  );
                })()}

                {/* Detail Konsep Terpilih */}
                {selectedGraphNode && (
                  <div
                    className={`p-4 sm:p-6 rounded-2xl border ${
                      darkMode
                        ? "bg-indigo-950/30 border-indigo-500/30"
                        : "bg-indigo-50/60 border-indigo-200/80"
                    }`}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-xs font-bold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
                        {selectedGraphNode.section} • {selectedGraphNode.label}
                      </span>
                    </div>
                    <p className="text-sm sm:text-[15px] leading-relaxed">
                      {selectedGraphNode.full_text}
                    </p>
                  </div>
                )}
              </div>
            )}

            {/* MODE 4: KUIS PEMAHAMAN */}
            {activeTab === "quiz" && (
              <div className="space-y-5 sm:space-y-6 pb-8">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-xs sm:text-sm text-zinc-500">
                    Uji daya ingat Anda terhadap inti bacaan:
                  </p>
                  {totalQuizzes > 0 && (
                    <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-indigo-600 text-white">
                      <Award className="w-3.5 h-3.5" />
                      Skor: {correctCount} / {totalQuizzes}
                    </span>
                  )}
                </div>

                <div className="space-y-4 sm:space-y-5">
                  {adaptiveData?.active_quizzes?.map((qItem) => {
                    const chosen = quizAnswers[qItem.id];
                    return (
                      <div
                        key={qItem.id}
                        className={`p-4 sm:p-6 rounded-2xl border space-y-3.5 sm:space-y-4 ${
                          darkMode
                            ? "bg-white/[0.03] border-zinc-800"
                            : "bg-white border-zinc-200/70 shadow-sm"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
                          <span>Pertanyaan {qItem.id}</span>
                          {chosen && (
                            <span
                              className={`font-semibold flex items-center gap-1 ${chosen === qItem.answer ? "text-emerald-500" : "text-rose-500"}`}
                            >
                              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                              <span>
                                {chosen === qItem.answer
                                  ? "Tepat"
                                  : `Jawaban: ${qItem.answer}`}
                              </span>
                            </span>
                          )}
                        </div>
                        <p className="text-[15px] sm:text-[16px] font-medium leading-relaxed">
                          {qItem.question}
                        </p>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                          {qItem.options.map((opt, idx) => {
                            const isSelected = chosen === opt;
                            const isCorrect = opt === qItem.answer;
                            let style = darkMode
                              ? "bg-zinc-900/80 border-zinc-800 hover:border-zinc-600"
                              : "bg-zinc-50 border-zinc-200 hover:border-zinc-400";
                            if (chosen) {
                              if (isCorrect)
                                style =
                                  "bg-emerald-500/15 border-emerald-500 text-emerald-600 dark:text-emerald-400 font-semibold";
                              else if (isSelected)
                                style =
                                  "bg-rose-500/15 border-rose-500 text-rose-600 dark:text-rose-400";
                            }
                            return (
                              <button
                                key={idx}
                                onClick={() =>
                                  setQuizAnswers((prev) => ({
                                    ...prev,
                                    [qItem.id]: opt,
                                  }))
                                }
                                className={`p-3.5 min-h-[44px] rounded-xl border text-left text-sm transition ${style}`}
                              >
                                {opt}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>

                {Object.keys(quizAnswers).length > 0 && (
                  <button
                    onClick={() => setQuizAnswers({})}
                    className="py-1.5 text-xs text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200 flex items-center gap-1.5"
                  >
                    <RotateCcw className="w-3.5 h-3.5" /> Ulangi Kuis
                  </button>
                )}
              </div>
            )}
          </>
        )}
      </main>

      {/* FLOATING PICTURE-IN-PICTURE WEBCAM BUBBLE */}
      {webcamEnabled && (
        <div
          className={`fixed bottom-20 right-3 sm:bottom-24 sm:right-6 z-40 rounded-2xl overflow-hidden shadow-2xl border-2 transition-all duration-300 ${
            postureStatus === "ok" ? "border-emerald-500/70" : "border-rose-500"
          } ${camExpanded ? "w-56 sm:w-80 aspect-video" : "w-32 sm:w-52 aspect-video"} bg-zinc-950`}
        >
          <video
            ref={videoRef}
            className="w-full h-full object-cover scale-x-[-1]"
            muted
            playsInline
            autoPlay
          />
          <div className="absolute top-1.5 left-1.5 sm:top-2 sm:left-2 px-1.5 sm:px-2 py-0.5 rounded-md bg-black/55 backdrop-blur-md text-[8px] sm:text-[9px] font-medium text-emerald-300 flex items-center gap-1">
            <ShieldCheck className="w-2.5 h-2.5 shrink-0" />
            <span>100% Lokal</span>
          </div>
          <button
            onClick={() => setCamExpanded(!camExpanded)}
            className="absolute top-1.5 right-1.5 sm:top-2 sm:right-2 p-1 sm:p-1.5 rounded-lg bg-black/50 text-white hover:bg-black/80"
            title="Ubah Ukuran Kamera"
          >
            {camExpanded ? (
              <Minimize2 className="w-3 h-3 sm:w-3.5 sm:h-3.5" />
            ) : (
              <Maximize2 className="w-3 h-3 sm:w-3.5 sm:h-3.5" />
            )}
          </button>
          <div
            className={`absolute bottom-1 left-1 right-1 sm:bottom-1.5 sm:left-1.5 sm:right-1.5 px-1.5 py-0.5 sm:px-2 sm:py-1 rounded-lg text-[9px] sm:text-[10px] font-medium text-center backdrop-blur-md truncate ${
              postureStatus === "ok"
                ? "bg-black/60 text-emerald-300"
                : "bg-rose-600/90 text-white"
            }`}
          >
            {postureStatus === "ok" && "Fokus Layar"}
            {postureStatus === "phone" && "Menunduk / HP"}
            {postureStatus === "away" && "Menoleh"}
          </div>
        </div>
      )}

      {/* Notifikasi Status Sistem / Kamera / Upload */}
      {systemNotice && (
        <div className="fixed bottom-20 sm:bottom-24 left-1/2 -translate-x-1/2 z-50 max-w-md w-[92vw] px-4 py-2.5 rounded-2xl bg-zinc-900/95 dark:bg-zinc-800 text-white text-xs shadow-lg border border-zinc-700 flex items-center justify-between gap-3">
          <span>{systemNotice}</span>
          <button
            onClick={() => setSystemNotice(null)}
            className="p-1 hover:bg-white/20 rounded-full shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* FLOATING SPATIAL DOCK */}
      <div className="fixed bottom-3 sm:bottom-6 left-1/2 -translate-x-1/2 z-40 w-[96vw] sm:w-auto max-w-full flex justify-center">
        <div
          className={`px-2 sm:px-3 py-1.5 sm:py-2 rounded-full border shadow-xl backdrop-blur-xl flex items-center justify-between sm:justify-center gap-0.5 sm:gap-2 max-w-full overflow-x-auto ${
            darkMode
              ? "bg-zinc-900/90 border-zinc-700/80"
              : "bg-white/95 border-zinc-200/90"
          }`}
        >
          {[
            { id: "read", label: "Baca", icon: FileText },
            { id: "summary", label: "Intisari", icon: ListChecks },
            { id: "map", label: "Peta", icon: GitBranch },
            { id: "quiz", label: "Kuis", icon: HelpCircle },
          ].map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id as typeof activeTab)}
                className={`px-2.5 sm:px-3.5 py-2 rounded-full text-[11px] sm:text-xs font-medium flex items-center gap-1 sm:gap-1.5 transition shrink-0 ${
                  active
                    ? "bg-indigo-600 text-white shadow-sm"
                    : darkMode
                      ? "text-zinc-400 hover:text-white hover:bg-zinc-800"
                      : "text-zinc-600 hover:text-zinc-900 hover:bg-zinc-100"
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}

          <div className="h-5 w-[1px] bg-zinc-300 dark:bg-zinc-700 mx-0.5 shrink-0" />

          <label
            title="Unggah Dokumen PDF"
            className={`cursor-pointer p-2 rounded-full transition shrink-0 ${
              darkMode
                ? "hover:bg-zinc-800 text-zinc-300"
                : "hover:bg-zinc-100 text-zinc-700"
            }`}
          >
            <Upload className="w-4 h-4" />
            <input
              type="file"
              accept=".pdf"
              onChange={handlePdfUpload}
              className="hidden"
            />
          </label>

          <button
            onClick={toggleWebcam}
            title={
              webcamEnabled
                ? "Matikan Kamera"
                : "Nyalakan Deteksi Kamera (100% Lokal)"
            }
            className={`p-2 rounded-full transition shrink-0 ${
              webcamEnabled
                ? "bg-emerald-500/15 text-emerald-500"
                : darkMode
                  ? "hover:bg-zinc-800 text-zinc-400"
                  : "hover:bg-zinc-100 text-zinc-600"
            }`}
          >
            {webcamEnabled ? (
              <Camera className="w-4 h-4" />
            ) : (
              <CameraOff className="w-4 h-4" />
            )}
          </button>

          <button
            onClick={() => setResearchMode(!researchMode)}
            title="Mode Riset (Izinkan pindah tab untuk mencari referensi)"
            className={`p-2 rounded-full transition shrink-0 ${
              researchMode
                ? "bg-teal-500/20 text-teal-500"
                : darkMode
                  ? "hover:bg-zinc-800 text-zinc-400"
                  : "hover:bg-zinc-100 text-zinc-600"
            }`}
          >
            <BookOpen className="w-4 h-4" />
          </button>

          <button
            onClick={() => setShowTechModal(true)}
            title="Diagnostik AI & Simulasi Presentasi"
            className={`p-2 rounded-full transition shrink-0 ${
              darkMode
                ? "hover:bg-zinc-800 text-zinc-400"
                : "hover:bg-zinc-100 text-zinc-600"
            }`}
          >
            <Sliders className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* MODAL 1: LAPORAN SESI BELAJAR */}
      {showReportModal && (
        <div className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4">
          <div
            className={`max-w-md w-full p-5 sm:p-6 rounded-3xl border shadow-2xl space-y-5 max-h-[90vh] overflow-y-auto ${
              darkMode
                ? "bg-zinc-900 border-zinc-800"
                : "bg-white border-zinc-200"
            }`}
          >
            <div className="flex items-center justify-between">
              <h3 className="font-bold text-base sm:text-lg">
                Ringkasan Sesi Belajar
              </h3>
              <button
                onClick={() => setShowReportModal(false)}
                className="p-1.5 rounded-full hover:bg-zinc-500/10"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-3 gap-2 sm:gap-3 text-center">
              <div
                className={`p-3 sm:p-3.5 rounded-2xl ${darkMode ? "bg-zinc-800/70" : "bg-zinc-50"}`}
              >
                <div className="text-lg sm:text-xl font-bold text-indigo-500">
                  {elapsedMinutes} mnt
                </div>
                <div className="text-[10px] sm:text-[11px] text-zinc-400 mt-0.5">
                  Durasi Sesi
                </div>
              </div>
              <div
                className={`p-3 sm:p-3.5 rounded-2xl ${darkMode ? "bg-zinc-800/70" : "bg-zinc-50"}`}
              >
                <div className="text-lg sm:text-xl font-bold text-emerald-500">
                  {avgFocusScore}%
                </div>
                <div className="text-[10px] sm:text-[11px] text-zinc-400 mt-0.5">
                  Rata-rata Fokus
                </div>
              </div>
              <div
                className={`p-3 sm:p-3.5 rounded-2xl ${darkMode ? "bg-zinc-800/70" : "bg-zinc-50"}`}
              >
                <div className="text-lg sm:text-xl font-bold text-amber-500">
                  {focusPercent}%
                </div>
                <div className="text-[10px] sm:text-[11px] text-zinc-400 mt-0.5">
                  Waktu Optimal
                </div>
              </div>
            </div>

            <p className="text-[11px] text-zinc-400 leading-relaxed">
              *<b>Waktu Optimal</b> menunjukkan persentase interval sesi di mana
              model 1D-CNN + Bi-LSTM mendeteksi kondisi <i>Deep Focus</i> stabil
              (tanpa gejala beban kognitif berlebih atau fragmentasi perhatian).
            </p>

            <div className="space-y-2 text-xs text-zinc-500">
              <p>
                <b>Dokumen:</b> {docTitle}
              </p>
              <p>
                <b>Mode Sensor:</b> {sensorStatusNote}
              </p>
              <p>
                <b>Poin Intisari Dipahami:</b> {completedChunksCount} dari{" "}
                {totalChunks} poin
              </p>
              <p>
                <b>Skor Kuis Pemahaman:</b> {correctCount} dari {totalQuizzes}{" "}
                benar
              </p>
            </div>

            <div className="flex gap-2">
              <button
                onClick={resetSessionAnalytics}
                className={`px-3.5 py-2.5 rounded-xl border text-xs font-medium flex items-center gap-1.5 ${
                  darkMode
                    ? "border-zinc-700 hover:bg-zinc-800 text-zinc-300"
                    : "border-zinc-200 hover:bg-zinc-50 text-zinc-600"
                }`}
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset Sesi
              </button>
              <button
                onClick={() => setShowReportModal(false)}
                className="flex-1 py-2.5 rounded-xl bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700"
              >
                Tutup Laporan
              </button>
            </div>
          </div>
        </div>
      )}

      {/* MODAL 2: SIMULASI & DIAGNOSTIK MODEL AI */}
      {showTechModal && (
        <div className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4">
          <div
            className={`max-w-md w-full p-5 sm:p-6 rounded-3xl border shadow-2xl space-y-5 max-h-[90vh] overflow-y-auto ${
              darkMode
                ? "bg-zinc-900 border-zinc-800"
                : "bg-white border-zinc-200"
            }`}
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Eye className="w-4 h-4 text-indigo-500" />
                <h3 className="font-bold text-sm sm:text-base">
                  Diagnostik 1D-CNN + Bi-LSTM
                </h3>
              </div>
              <button
                onClick={() => setShowTechModal(false)}
                className="p-1.5 rounded-full hover:bg-zinc-500/10"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div>
              <p className="text-xs text-zinc-400 mb-2.5">
                Simulasi Kondisi Kognitif Instan (Demo):
              </p>
              <div className="grid grid-cols-3 gap-2">
                <button
                  onClick={() => {
                    runDemoPreset("focus");
                    setShowTechModal(false);
                  }}
                  className="py-2.5 rounded-xl text-xs font-semibold bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 hover:bg-emerald-500/25"
                >
                  Deep Focus
                </button>
                <button
                  onClick={() => {
                    runDemoPreset("overload");
                    setShowTechModal(false);
                  }}
                  className="py-2.5 rounded-xl text-xs font-semibold bg-amber-500/15 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25"
                >
                  Overload
                </button>
                <button
                  onClick={() => {
                    runDemoPreset("fragmented");
                    setShowTechModal(false);
                  }}
                  className="py-2.5 rounded-xl text-xs font-semibold bg-rose-500/15 text-rose-600 dark:text-rose-400 hover:bg-rose-500/25"
                >
                  Fragmented
                </button>
              </div>
            </div>

            <div className="space-y-2 text-xs pt-2 border-t border-zinc-200/70 dark:border-zinc-800">
              <div className="flex items-center justify-between mb-1">
                <span className="text-zinc-400">
                  Monitoring Real-Time (5s):
                </span>
                <button
                  onClick={() => setIsMonitoring(!isMonitoring)}
                  className="font-semibold text-indigo-500"
                >
                  {isMonitoring ? "Aktif" : "Dijeda"}
                </button>
              </div>
              {Object.entries(prediction.probabilities).map(([label, prob]) => (
                <div key={label} className="space-y-1">
                  <div className="flex justify-between">
                    <span>{label}</span>
                    <span className="font-mono font-semibold">
                      {(prob * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-zinc-500/15 overflow-hidden">
                    <div
                      style={{ width: `${prob * 100}%` }}
                      className="h-full bg-indigo-500"
                    />
                  </div>
                </div>
              ))}
              <p className="pt-2 text-[11px] font-mono text-zinc-400">
                EAR: {earValue.toFixed(2)} • Yaw: {yawValue.toFixed(1)}° •
                Pitch: {pitchValue.toFixed(1)}°
              </p>
            </div>
          </div>
        </div>
      )}

      {/* MODAL 3: WELCOME & QUICK GUIDE UNTUK RESPONDEN */}
      {showWelcomeModal && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div
            className={`max-w-md w-full p-5 sm:p-6 rounded-3xl border shadow-2xl space-y-5 max-h-[90vh] overflow-y-auto ${
              darkMode
                ? "bg-zinc-900 border-zinc-800 text-zinc-100"
                : "bg-white border-zinc-200 text-zinc-900"
            }`}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-2xl bg-gradient-to-tr from-indigo-600 to-violet-500 text-white flex items-center justify-center font-bold text-sm shadow-md shrink-0">
                  CF
                </div>
                <div>
                  <h3 className="font-bold text-base sm:text-lg leading-tight">
                    Selamat Datang di CognitiveFlow AI
                  </h3>
                  <p className="text-xs text-zinc-500 mt-0.5">
                    Asisten Baca Adaptif Berbasis Deteksi Fokus
                  </p>
                </div>
              </div>
              <button
                onClick={() => setShowWelcomeModal(false)}
                className="p-1.5 rounded-full hover:bg-zinc-500/10 shrink-0"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-3 text-xs sm:text-sm">
              <div
                className={`p-3.5 rounded-2xl flex gap-3 items-start ${
                  darkMode ? "bg-zinc-800/70" : "bg-indigo-50/70"
                }`}
              >
                <span className="w-6 h-6 rounded-full bg-indigo-600 text-white text-xs font-bold flex items-center justify-center shrink-0 mt-0.5">
                  1
                </span>
                <div>
                  <p className="font-semibold">Baca Materi atau Unggah PDF</p>
                  <p className="text-xs text-zinc-500 mt-0.5 leading-relaxed">
                    Gunakan teks contoh yang tersedia atau klik{" "}
                    <b>Unggah PDF</b>. Ketuk paragraf mana saja untuk{" "}
                    <i>Spotlight Mode</i> atau klik{" "}
                    <b>Tampilkan Inti Paragraf</b>.
                  </p>
                </div>
              </div>

              <div
                className={`p-3.5 rounded-2xl flex gap-3 items-start ${
                  darkMode ? "bg-zinc-800/70" : "bg-emerald-50/70"
                }`}
              >
                <span className="w-6 h-6 rounded-full bg-emerald-600 text-white text-xs font-bold flex items-center justify-center shrink-0 mt-0.5">
                  2
                </span>
                <div>
                  <p className="font-semibold">
                    Deteksi Fokus Otomatis (Opsional Kamera)
                  </p>
                  <p className="text-xs text-zinc-500 mt-0.5 leading-relaxed">
                    AI memantau ritme baca Anda secara otomatis. Anda juga bisa
                    menekan ikon <b>Kamera</b> di bilah bawah (diproses{" "}
                    <b>100% lokal</b> di perangkat Anda, tidak direkam).
                  </p>
                </div>
              </div>

              <div
                className={`p-3.5 rounded-2xl flex gap-3 items-start ${
                  darkMode ? "bg-zinc-800/70" : "bg-amber-50/70"
                }`}
              >
                <span className="w-6 h-6 rounded-full bg-amber-500 text-white text-xs font-bold flex items-center justify-center shrink-0 mt-0.5">
                  3
                </span>
                <div>
                  <p className="font-semibold">
                    Coba Tab Intisari, Peta Konsep & Kuis
                  </p>
                  <p className="text-xs text-zinc-500 mt-0.5 leading-relaxed">
                    Gunakan bilah navigasi di bawah layar untuk melihat
                    ringkasan poin, peta visual, dan kuis pemahaman otomatis.
                  </p>
                </div>
              </div>
            </div>

            <button
              onClick={() => setShowWelcomeModal(false)}
              className="w-full py-3 rounded-2xl bg-indigo-600 text-white text-xs sm:text-sm font-semibold hover:bg-indigo-700 transition shadow-sm"
            >
              Mulai Mencoba Aplikasi
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
