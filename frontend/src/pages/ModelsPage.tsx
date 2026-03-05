import { useEffect, useState } from "react";
import type { ModelInfo } from "../lib/api";
import { getModels, downloadModel } from "../lib/api";

const MODEL_INFO: Record<string, { desc: string; size: string; classes: string; speed: string }> = {
  "yolov8n.pt": {
    desc: "Nano — fastest, least accurate. Good for real-time webcam.",
    size: "~6 MB",
    classes: "80 COCO classes (person, car, dog, chair...)",
    speed: "Ultra fast",
  },
  "yolov8s.pt": {
    desc: "Small — good balance of speed and accuracy.",
    size: "~22 MB",
    classes: "80 COCO classes (person, car, dog, chair...)",
    speed: "Fast",
  },
  "yolov8m.pt": {
    desc: "Medium — best accuracy among standard models. Slower.",
    size: "~50 MB",
    classes: "80 COCO classes (person, car, dog, chair...)",
    speed: "Medium",
  },
  "yolov8n-obb.pt": {
    desc: "Nano OBB — oriented bounding boxes for aerial/satellite imagery.",
    size: "~6 MB",
    classes: "15 DOTA classes (plane, ship, vehicle, bridge, helicopter...)",
    speed: "Ultra fast",
  },
  "yolov8s-obb.pt": {
    desc: "Small OBB — better accuracy for aerial detection.",
    size: "~22 MB",
    classes: "15 DOTA classes (plane, ship, vehicle, bridge, helicopter...)",
    speed: "Fast",
  },
  "yolov8m-obb.pt": {
    desc: "Medium OBB — best aerial detection accuracy.",
    size: "~50 MB",
    classes: "15 DOTA classes (plane, ship, vehicle, bridge, helicopter...)",
    speed: "Medium",
  },
};

export default function ModelsPage() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [downloading, setDownloading] = useState<Set<string>>(new Set());
  const [error, setError] = useState("");

  const refresh = async () => {
    const list = await getModels();
    setModels(list);
  };

  useEffect(() => {
    refresh();
  }, []);

  const handleDownload = async (name: string) => {
    setDownloading((prev) => new Set(prev).add(name));
    setError("");
    try {
      await downloadModel(name);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Download failed");
    } finally {
      setDownloading((prev) => {
        const next = new Set(prev);
        next.delete(name);
        return next;
      });
    }
  };

  return (
    <div className="p-6 max-w-3xl mx-auto">
      <h1 className="text-2xl font-bold text-white mb-2">Models</h1>
      <p className="text-gray-400 text-sm mb-6">
        Download and manage YOLO detection models. Downloaded models are available
        in Live Detect. Emotion detection uses DeepFace (auto-downloaded on first use).
      </p>

      {error && <p className="text-red-400 mb-4 text-sm">{error}</p>}

      <div className="space-y-3">
        {models.map((m) => {
          const isDownloading = downloading.has(m.name);
          const isObb = m.name.includes("-obb");
          const info = MODEL_INFO[m.name];
          return (
            <div
              key={m.name}
              className="bg-gray-900 border border-gray-700 rounded-lg px-4 py-3"
            >
              <div className="flex items-center justify-between mb-1">
                <div className="flex items-center gap-2">
                  <span className="text-white font-medium text-sm">
                    {m.name}
                  </span>
                  {isObb ? (
                    <span className="text-xs bg-purple-600/30 text-purple-300 px-2 py-0.5 rounded">
                      Aerial / DOTA
                    </span>
                  ) : (
                    <span className="text-xs bg-blue-600/30 text-blue-300 px-2 py-0.5 rounded">
                      General / COCO
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-3">
                  {m.ready && (
                    <span className="text-green-400 text-xs font-medium">
                      Ready
                    </span>
                  )}
                  {m.downloaded && !m.ready && (
                    <span className="text-gray-400 text-xs">Downloaded</span>
                  )}
                  {!m.downloaded && !isDownloading && (
                    <button
                      onClick={() => handleDownload(m.name)}
                      className="bg-blue-600 text-white px-3 py-1 rounded text-xs font-medium hover:bg-blue-500 transition-colors"
                    >
                      Download
                    </button>
                  )}
                  {isDownloading && (
                    <span className="text-yellow-400 text-xs animate-pulse">
                      Downloading...
                    </span>
                  )}
                </div>
              </div>
              {info && (
                <div className="text-xs text-gray-500 space-y-0.5 mt-1">
                  <p>{info.desc}</p>
                  <p>
                    <span className="text-gray-400">{info.classes}</span>
                    {" — "}
                    <span className="text-gray-400">{info.size}</span>
                    {" — "}
                    <span className="text-gray-400">{info.speed}</span>
                  </p>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Hand model */}
      <h2 className="text-lg font-bold text-white mt-8 mb-3">Hand Detection</h2>
      <div className="bg-gray-900 border border-gray-700 rounded-lg px-4 py-3">
        <div className="flex items-center justify-between mb-1">
          <div className="flex items-center gap-2">
            <span className="text-white font-medium text-sm">MediaPipe Hands</span>
            <span className="text-xs bg-cyan-600/30 text-cyan-300 px-2 py-0.5 rounded">
              Hands / Gesture
            </span>
          </div>
          <span className="text-green-400 text-xs font-medium">Built-in</span>
        </div>
        <div className="text-xs text-gray-500 space-y-0.5 mt-1">
          <p>21-point hand landmark detection + gesture classification (thumbs up, peace, fist, rock, pointing, OK...).</p>
          <p>
            <span className="text-gray-400">Up to 4 hands, skeleton overlay with emoji display</span>
            {" — "}
            <span className="text-gray-400">~10 MB</span>
            {" — "}
            <span className="text-gray-400">Fast</span>
          </p>
        </div>
      </div>

      {/* Emotion model */}
      <h2 className="text-lg font-bold text-white mt-8 mb-3">Emotion Detection</h2>
      <div className="bg-gray-900 border border-gray-700 rounded-lg px-4 py-3">
        <div className="flex items-center justify-between mb-1">
          <div className="flex items-center gap-2">
            <span className="text-white font-medium text-sm">DeepFace</span>
            <span className="text-xs bg-pink-600/30 text-pink-300 px-2 py-0.5 rounded">
              Emotion / Face
            </span>
          </div>
          <span className="text-green-400 text-xs font-medium">Auto-download</span>
        </div>
        <div className="text-xs text-gray-500 space-y-0.5 mt-1">
          <p>Face detection + emotion classification (happy, sad, angry, surprise, fear, disgust, neutral).</p>
          <p>
            <span className="text-gray-400">Trained on FER2013 dataset (35k images, 7 emotions)</span>
            {" — "}
            <span className="text-gray-400">~6 MB</span>
            {" — "}
            <span className="text-gray-400">Fast</span>
          </p>
        </div>
      </div>
    </div>
  );
}
