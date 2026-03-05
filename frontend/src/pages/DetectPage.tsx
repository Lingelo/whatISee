import { useCallback, useEffect, useRef, useState } from "react";
import DetectionCanvas from "../components/DetectionCanvas";
import type { BoundingBox, DetectionResult, EmotionFace, HandDetection, ModelInfo } from "../lib/api";
import { detectImage, detectEmotions, detectHands, getModels } from "../lib/api";

const EMOTION_COLORS: Record<string, string> = {
  happy: "#22c55e",
  sad: "#3b82f6",
  angry: "#ef4444",
  surprise: "#f97316",
  fear: "#a855f7",
  disgust: "#84cc16",
  neutral: "#94a3b8",
};

const HAND_COLORS = ["#22d3ee", "#f472b6", "#a3e635", "#fb923c"];

type DetectMode = "objects" | "emotions" | "hands";

export default function DetectPage() {
  const [source, setSource] = useState<"upload" | "webcam">("upload");
  const [detectMode, setDetectMode] = useState<DetectMode>("objects");
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [confidence, setConfidence] = useState(0.25);
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [emotionResult, setEmotionResult] = useState<EmotionFace[] | null>(null);
  const [handsResult, setHandsResult] = useState<HandDetection[] | null>(null);
  const [imageSrc, setImageSrc] = useState<string>("");
  const prevImageSrc = useRef<string>("");
  const [loading, setLoading] = useState(false);
  const [loadingMsg, setLoadingMsg] = useState("");

  // Webcam refs
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamDetections, setWebcamDetections] = useState<BoundingBox[]>([]);
  const [webcamEmotions, setWebcamEmotions] = useState<EmotionFace[]>([]);
  const [webcamHands, setWebcamHands] = useState<HandDetection[]>([]);
  const animFrameRef = useRef<number>(0);
  const busyRef = useRef(false);

  useEffect(() => {
    getModels().then(setModels).catch(() => {});
  }, []);

  const clearResults = () => {
    setResult(null);
    setEmotionResult(null);
    setHandsResult(null);
    setWebcamDetections([]);
    setWebcamEmotions([]);
    setWebcamHands([]);
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (prevImageSrc.current) URL.revokeObjectURL(prevImageSrc.current);
    const newSrc = URL.createObjectURL(file);
    prevImageSrc.current = newSrc;
    setImageSrc(newSrc);
    setLoading(true);
    clearResults();

    try {
      if (detectMode === "emotions") {
        setLoadingMsg("Analyzing emotions...");
        const res = await detectEmotions(file, confidence);
        setEmotionResult(res.faces);
      } else if (detectMode === "hands") {
        setLoadingMsg("Detecting hands...");
        const res = await detectHands(file, confidence);
        setHandsResult(res.hands);
      } else {
        const modelToUse = selectedModel || undefined;
        const modelInfo = models.find((m) => m.name === modelToUse);
        if (modelInfo && !modelInfo.ready) {
          setLoadingMsg(
            modelInfo.downloaded
              ? `Loading ${modelInfo.name}...`
              : `Downloading ${modelInfo.name} (first use)...`
          );
        } else {
          setLoadingMsg("Detecting...");
        }
        const res = await detectImage(file, modelToUse, confidence);
        setResult(res);
        getModels().then(setModels).catch(() => {});
      }
    } catch (err) {
      console.error(err);
    }
    setLoadingMsg("");
    setLoading(false);
  };

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setWebcamActive(true);
      }
    } catch (err) {
      console.error("Webcam access denied", err);
    }
  };

  const stopWebcam = () => {
    if (videoRef.current?.srcObject) {
      (videoRef.current.srcObject as MediaStream)
        .getTracks()
        .forEach((t) => t.stop());
      videoRef.current.srcObject = null;
    }
    setWebcamActive(false);
    cancelAnimationFrame(animFrameRef.current);
  };

  const detectFrame = useCallback(async () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2 || busyRef.current) {
      animFrameRef.current = requestAnimationFrame(detectFrame);
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(video, 0, 0);

    busyRef.current = true;
    canvas.toBlob(async (blob) => {
      if (!blob) { busyRef.current = false; return; }
      const file = new File([blob], "frame.jpg", { type: "image/jpeg" });
      try {
        if (detectMode === "emotions") {
          const emoRes = await detectEmotions(file, confidence);
          setWebcamEmotions(emoRes.faces);
        } else if (detectMode === "hands") {
          const handRes = await detectHands(file, confidence);
          setWebcamHands(handRes.hands);
        } else {
          const res = await detectImage(file, selectedModel || undefined, confidence);
          setWebcamDetections(res.detections);
        }
      } catch {
        // skip frame on error
      }
      busyRef.current = false;
      animFrameRef.current = requestAnimationFrame(detectFrame);
    }, "image/jpeg", 0.8);
  }, [selectedModel, confidence, detectMode]);

  useEffect(() => {
    if (webcamActive) {
      animFrameRef.current = requestAnimationFrame(detectFrame);
    }
    return () => cancelAnimationFrame(animFrameRef.current);
  }, [webcamActive, detectFrame]);

  const switchMode = (mode: DetectMode) => {
    setDetectMode(mode);
    setSelectedModel("");
    clearResults();
  };

  return (
    <div className="p-6 max-w-5xl mx-auto">
      <h1 className="text-2xl font-bold text-white mb-6">Live Detection</h1>

      {/* Controls */}
      <div className="flex gap-4 mb-6 items-center flex-wrap">
        {/* Source toggle */}
        <div className="flex gap-2">
          <button
            onClick={() => { setSource("upload"); stopWebcam(); }}
            className={`px-3 py-1.5 rounded text-sm ${source === "upload" ? "bg-blue-600 text-white" : "bg-gray-700 text-gray-300"}`}
          >
            Upload
          </button>
          <button
            onClick={() => setSource("webcam")}
            className={`px-3 py-1.5 rounded text-sm ${source === "webcam" ? "bg-blue-600 text-white" : "bg-gray-700 text-gray-300"}`}
          >
            Webcam
          </button>
        </div>

        <div className="w-px h-6 bg-gray-700" />

        {/* Detect mode toggle */}
        <div className="flex gap-2">
          <button
            onClick={() => switchMode("objects")}
            className={`px-3 py-1.5 rounded text-sm ${detectMode === "objects" ? "bg-green-600 text-white" : "bg-gray-700 text-gray-300"}`}
          >
            Objects
          </button>
          <button
            onClick={() => switchMode("emotions")}
            className={`px-3 py-1.5 rounded text-sm ${detectMode === "emotions" ? "bg-purple-600 text-white" : "bg-gray-700 text-gray-300"}`}
          >
            Emotions
          </button>
          <button
            onClick={() => switchMode("hands")}
            className={`px-3 py-1.5 rounded text-sm ${detectMode === "hands" ? "bg-cyan-600 text-white" : "bg-gray-700 text-gray-300"}`}
          >
            Hands
          </button>
        </div>

        <div className="w-px h-6 bg-gray-700" />

        <label className="text-sm text-gray-300">
          Model
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="ml-2 bg-gray-700 text-white rounded px-2 py-1 text-sm"
          >
            <option value="">Default</option>
            {detectMode === "objects" && models.map((m) => (
              <option key={m.name} value={m.name}>
                {m.name} {m.ready ? "" : m.downloaded ? "(not loaded)" : "(download required)"}
              </option>
            ))}
            {detectMode === "emotions" && (
              <option value="deepface">DeepFace (VGG-Face)</option>
            )}
            {detectMode === "hands" && (
              <option value="mediapipe">MediaPipe Hands</option>
            )}
          </select>
        </label>

        <label className="text-sm text-gray-300">
          Confidence: {confidence.toFixed(2)}
          <input
            type="range"
            min={0.05}
            max={0.95}
            step={0.05}
            value={confidence}
            onChange={(e) => setConfidence(parseFloat(e.target.value))}
            className="ml-2 w-32"
          />
        </label>
      </div>

      {/* Upload mode */}
      {source === "upload" && (
        <div>
          <input
            type="file"
            accept="image/*"
            onChange={handleUpload}
            className="mb-4 text-gray-300"
          />
          {loading && (
            <p className="text-yellow-400 animate-pulse">{loadingMsg || "Detecting..."}</p>
          )}

          {/* Object detection result */}
          {imageSrc && result && detectMode === "objects" && (
            <div>
              <DetectionCanvas
                imageSrc={imageSrc}
                detections={result.detections}
                width={800}
              />
              <p className="text-gray-400 mt-2 text-sm">
                {result.detections.length} objects detected in{" "}
                {result.inference_time_ms}ms ({result.model_name})
              </p>
            </div>
          )}

          {/* Emotion detection result */}
          {imageSrc && emotionResult && detectMode === "emotions" && (
            <div>
              <EmotionCanvas imageSrc={imageSrc} faces={emotionResult} width={800} />
              <p className="text-gray-400 mt-2 text-sm">
                {emotionResult.length} face{emotionResult.length !== 1 ? "s" : ""} detected
              </p>
              {emotionResult.map((face, i) => (
                <div key={i} className="mt-2 bg-gray-900 rounded-lg p-3 inline-block mr-3">
                  <p className="text-white text-sm font-medium mb-1">
                    Face {i + 1}:{" "}
                    <span style={{ color: EMOTION_COLORS[face.dominant_emotion] || "#fff" }}>
                      {face.dominant_emotion}
                    </span>
                    {" "}({face.confidence * 100}%)
                  </p>
                  <div className="flex gap-1 flex-wrap">
                    {Object.entries(face.emotions)
                      .sort(([, a], [, b]) => b - a)
                      .map(([emotion, score]) => (
                        <span
                          key={emotion}
                          className="text-xs px-1.5 py-0.5 rounded"
                          style={{
                            backgroundColor: (EMOTION_COLORS[emotion] || "#555") + "22",
                            color: EMOTION_COLORS[emotion] || "#aaa",
                          }}
                        >
                          {emotion} {score.toFixed(0)}%
                        </span>
                      ))}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Hand detection result */}
          {imageSrc && handsResult && detectMode === "hands" && (
            <div>
              <HandCanvas imageSrc={imageSrc} hands={handsResult} width={800} />
              <p className="text-gray-400 mt-2 text-sm">
                {handsResult.length} hand{handsResult.length !== 1 ? "s" : ""} detected
              </p>
              {handsResult.map((hand, i) => (
                <div key={i} className="mt-2 bg-gray-900 rounded-lg p-3 inline-block mr-3">
                  <p className="text-white text-sm font-medium">
                    <span className="text-2xl mr-2">{hand.emoji}</span>
                    {hand.hand} hand — {hand.gesture}
                    <span className="text-gray-400 ml-2">
                      {(hand.confidence * 100).toFixed(0)}%
                    </span>
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Webcam mode */}
      {source === "webcam" && (
        <div>
          <div className="flex gap-2 mb-4">
            {!webcamActive ? (
              <button onClick={startWebcam} className="bg-green-600 text-white px-4 py-2 rounded">
                Start Webcam
              </button>
            ) : (
              <button onClick={stopWebcam} className="bg-red-600 text-white px-4 py-2 rounded">
                Stop
              </button>
            )}
          </div>
          <div className="relative inline-block">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="rounded-lg max-w-full"
            />
            {/* Object overlay */}
            {detectMode === "objects" && (
              <svg className="absolute top-0 left-0 w-full h-full pointer-events-none">
                {webcamDetections.map((det, i) => {
                  const video = videoRef.current;
                  if (!video) return null;
                  const sx = video.clientWidth / video.videoWidth;
                  const sy = video.clientHeight / video.videoHeight;
                  return (
                    <g key={i}>
                      <rect
                        x={det.x1 * sx} y={det.y1 * sy}
                        width={(det.x2 - det.x1) * sx} height={(det.y2 - det.y1) * sy}
                        fill="none" stroke="#ef4444" strokeWidth={2}
                      />
                      <text x={det.x1 * sx} y={det.y1 * sy - 4}
                        fill="#ef4444" fontSize={12} fontFamily="monospace" fontWeight="bold">
                        {det.class_name} {(det.confidence * 100).toFixed(0)}%
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
            {/* Emotion overlay */}
            {detectMode === "emotions" && (
              <svg className="absolute top-0 left-0 w-full h-full pointer-events-none">
                {webcamEmotions.map((face, i) => {
                  const video = videoRef.current;
                  if (!video) return null;
                  const sx = video.clientWidth / video.videoWidth;
                  const sy = video.clientHeight / video.videoHeight;
                  const color = EMOTION_COLORS[face.dominant_emotion] || "#fff";
                  return (
                    <g key={i}>
                      <rect
                        x={face.x1 * sx} y={face.y1 * sy}
                        width={(face.x2 - face.x1) * sx} height={(face.y2 - face.y1) * sy}
                        fill="none" stroke={color} strokeWidth={2}
                      />
                      <text x={face.x1 * sx} y={face.y1 * sy - 4}
                        fill={color} fontSize={14} fontFamily="monospace" fontWeight="bold">
                        {face.dominant_emotion} {(face.confidence * 100).toFixed(0)}%
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
            {/* Hand overlay */}
            {detectMode === "hands" && (
              <svg className="absolute top-0 left-0 w-full h-full pointer-events-none">
                {webcamHands.map((hand, i) => {
                  const video = videoRef.current;
                  if (!video) return null;
                  const sx = video.clientWidth / video.videoWidth;
                  const sy = video.clientHeight / video.videoHeight;
                  const color = HAND_COLORS[i % HAND_COLORS.length];
                  return (
                    <g key={i}>
                      {/* Skeleton lines */}
                      {hand.connections.map(([a, b], ci) => (
                        <line
                          key={ci}
                          x1={hand.landmarks[a].px * sx}
                          y1={hand.landmarks[a].py * sy}
                          x2={hand.landmarks[b].px * sx}
                          y2={hand.landmarks[b].py * sy}
                          stroke={color}
                          strokeWidth={2}
                          opacity={0.8}
                        />
                      ))}
                      {/* Landmark dots */}
                      {hand.landmarks.map((lm, li) => (
                        <circle
                          key={li}
                          cx={lm.px * sx}
                          cy={lm.py * sy}
                          r={3}
                          fill="#fff"
                          stroke={color}
                          strokeWidth={1}
                        />
                      ))}
                      {/* Emoji + gesture label */}
                      <text
                        x={hand.bbox.x1 * sx}
                        y={hand.bbox.y1 * sy - 8}
                        fill={color}
                        fontSize={16}
                        fontFamily="monospace"
                        fontWeight="bold"
                      >
                        {hand.emoji} {hand.gesture} ({hand.hand})
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
          <canvas ref={canvasRef} className="hidden" />
        </div>
      )}
    </div>
  );
}

/** Canvas that draws emotion bounding boxes on a static image */
function EmotionCanvas({
  imageSrc,
  faces,
  width,
}: {
  imageSrc: string;
  faces: EmotionFace[];
  width: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const scale = width / img.width;
      canvas.width = width;
      canvas.height = img.height * scale;
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      for (const face of faces) {
        const color = EMOTION_COLORS[face.dominant_emotion] || "#22c55e";
        const x = face.x1 * scale;
        const y = face.y1 * scale;
        const w = (face.x2 - face.x1) * scale;
        const h = (face.y2 - face.y1) * scale;

        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        const label = `${face.dominant_emotion} ${(face.confidence * 100).toFixed(0)}%`;
        ctx.font = "bold 14px monospace";
        const tm = ctx.measureText(label);
        ctx.fillStyle = color;
        ctx.fillRect(x, y - 18, tm.width + 8, 18);
        ctx.fillStyle = "#fff";
        ctx.fillText(label, x + 4, y - 4);
      }
    };
    img.src = imageSrc;
  }, [imageSrc, faces, width]);

  return <canvas ref={canvasRef} className="rounded-lg max-w-full" />;
}

/** Canvas that draws hand skeletons, landmarks, and emoji on a static image */
function HandCanvas({
  imageSrc,
  hands,
  width,
}: {
  imageSrc: string;
  hands: HandDetection[];
  width: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const scale = width / img.width;
      canvas.width = width;
      canvas.height = img.height * scale;
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      hands.forEach((hand, i) => {
        const color = HAND_COLORS[i % HAND_COLORS.length];

        // Draw skeleton connections
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.globalAlpha = 0.8;
        for (const [a, b] of hand.connections) {
          const la = hand.landmarks[a];
          const lb = hand.landmarks[b];
          ctx.beginPath();
          ctx.moveTo(la.px * scale, la.py * scale);
          ctx.lineTo(lb.px * scale, lb.py * scale);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;

        // Draw landmark dots
        for (const lm of hand.landmarks) {
          ctx.beginPath();
          ctx.arc(lm.px * scale, lm.py * scale, 4, 0, Math.PI * 2);
          ctx.fillStyle = "#fff";
          ctx.fill();
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }

        // Emoji + label above bbox
        const label = `${hand.emoji} ${hand.gesture} (${hand.hand})`;
        ctx.font = "bold 16px monospace";
        const tm = ctx.measureText(label);
        const lx = hand.bbox.x1 * scale;
        const ly = hand.bbox.y1 * scale - 8;
        ctx.fillStyle = "rgba(0,0,0,0.6)";
        ctx.fillRect(lx - 2, ly - 16, tm.width + 8, 20);
        ctx.fillStyle = color;
        ctx.fillText(label, lx + 2, ly);
      });
    };
    img.src = imageSrc;
  }, [imageSrc, hands, width]);

  return <canvas ref={canvasRef} className="rounded-lg max-w-full" />;
}
