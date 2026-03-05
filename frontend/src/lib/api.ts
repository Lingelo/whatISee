const API_BASE = "/api";

async function throwApiError(res: Response): never {
  const text = await res.text();
  try {
    const json = JSON.parse(text);
    throw new Error(json.detail || json.message || text);
  } catch (e) {
    if (e instanceof Error && e.message !== text) throw e;
    throw new Error(text);
  }
}

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  class_id: number;
  class_name: string;
}

export interface DetectionResult {
  image_width: number;
  image_height: number;
  detections: BoundingBox[];
  model_name: string;
  inference_time_ms: number;
}

export async function detectImage(
  file: File,
  model?: string,
  confidence?: number
): Promise<DetectionResult> {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams();
  if (model) params.set("model", model);
  if (confidence != null) params.set("confidence", String(confidence));

  const res = await fetch(
    `${API_BASE}/detect/image?${params}`,
    { method: "POST", body: form }
  );
  if (!res.ok) await throwApiError(res);
  return res.json();
}

export interface ModelInfo {
  name: string;
  ready: boolean;
  downloaded: boolean;
  downloading: boolean;
}

export async function getModels(): Promise<ModelInfo[]> {
  const res = await fetch(`${API_BASE}/detect/models`);
  if (!res.ok) await throwApiError(res);
  return res.json();
}

export interface EmotionFace {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  dominant_emotion: string;
  emotions: Record<string, number>;
  confidence: number;
}

export interface EmotionResult {
  faces: EmotionFace[];
}

export async function detectEmotions(file: File, confidence?: number): Promise<EmotionResult> {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams();
  if (confidence != null) params.set("confidence", String(confidence));
  const res = await fetch(`${API_BASE}/detect/emotions?${params}`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) await throwApiError(res);
  return res.json();
}

export interface HandLandmark {
  x: number;
  y: number;
  px: number;
  py: number;
}

export interface HandDetection {
  hand: string;
  landmarks: HandLandmark[];
  connections: [number, number][];
  gesture: string;
  emoji: string;
  confidence: number;
  bbox: { x1: number; y1: number; x2: number; y2: number };
}

export interface HandsResult {
  hands: HandDetection[];
}

export async function detectHands(file: File, confidence?: number): Promise<HandsResult> {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams();
  if (confidence != null) params.set("confidence", String(confidence));
  const res = await fetch(`${API_BASE}/detect/hands?${params}`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) await throwApiError(res);
  return res.json();
}

export async function downloadModel(modelName: string): Promise<void> {
  const res = await fetch(`${API_BASE}/detect/models/${modelName}/download`, {
    method: "POST",
  });
  if (!res.ok) await throwApiError(res);
}
