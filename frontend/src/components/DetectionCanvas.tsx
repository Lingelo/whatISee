import { useEffect, useRef } from "react";
import type { BoundingBox } from "../lib/api";

interface Props {
  imageSrc: string;
  detections: BoundingBox[];
  width?: number;
}

const COLORS = [
  "#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4",
  "#3b82f6", "#8b5cf6", "#ec4899", "#f43f5e", "#14b8a6",
];

export default function DetectionCanvas({ imageSrc, detections, width }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = new Image();
    img.onload = () => {
      const scale = width ? width / img.width : 1;
      canvas.width = img.width * scale;
      canvas.height = img.height * scale;

      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      for (const det of detections) {
        const color = COLORS[det.class_id % COLORS.length];
        const x = det.x1 * scale;
        const y = det.y1 * scale;
        const w = (det.x2 - det.x1) * scale;
        const h = (det.y2 - det.y1) * scale;

        // Box
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        // Label
        const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`;
        ctx.font = "bold 12px monospace";
        const metrics = ctx.measureText(label);
        const labelH = 18;

        ctx.fillStyle = color;
        ctx.fillRect(x, y - labelH, metrics.width + 8, labelH);
        ctx.fillStyle = "#fff";
        ctx.fillText(label, x + 4, y - 5);
      }
    };
    img.src = imageSrc;
  }, [imageSrc, detections, width]);

  return <canvas ref={canvasRef} className="max-w-full rounded-lg shadow-lg" />;
}
