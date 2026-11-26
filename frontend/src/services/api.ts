// Dev: separate backend on :8000. Production build: the backend serves this app, so use the same origin.
export const API_URL = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? "http://127.0.0.1:8000" : "");

export type MediaType = "image" | "video" | "audio";

export interface PredictionDetails {
  width?: number;
  height?: number;
  frames_analyzed?: number;
  faces?: string[];
  duration_seconds?: number;
  analyzed_seconds?: number;
}

export interface PredictionResult {
  filename: string;
  file_type: MediaType;
  prediction: "real" | "fake" | "unavailable";
  model?: string;
  confidence?: number;
  fake_probability?: number;
  real_probability?: number;
  processing_ms?: number;
  details?: PredictionDetails;
  message?: string;
}

export interface ModelInfo {
  name: string;
  available: boolean;
  accuracy: number | null;
  auc: number | null;
  metric_split: "test" | "validation" | null;
}

export interface Health {
  status: string;
  models: Record<MediaType, ModelInfo>;
  extensions: string[];
}

async function readJson<T>(response: Response): Promise<T> {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || data.message || `Request failed (${response.status})`);
  }
  return data as T;
}

export async function getHealth(): Promise<Health> {
  return readJson<Health>(await fetch(`${API_URL}/health`));
}

export async function predictFile(file: File): Promise<PredictionResult> {
  const formData = new FormData();
  formData.append("file", file);
  return readJson<PredictionResult>(await fetch(`${API_URL}/predict`, { method: "POST", body: formData }));
}

export interface Sample {
  name: string;
  type: MediaType;
  label: "real" | "fake";
  url: string;
}

export async function getSamples(): Promise<Sample[]> {
  return readJson<Sample[]>(await fetch(`${API_URL}/samples`));
}

export async function loadSample(sample: Sample): Promise<File> {
  const blob = await (await fetch(`${API_URL}${sample.url}`)).blob();
  return new File([blob], sample.name, { type: blob.type });
}

export function mediaTypeOf(file: File): MediaType | null {
  if (file.type.startsWith("image/")) return "image";
  if (file.type.startsWith("video/")) return "video";
  if (file.type.startsWith("audio/")) return "audio";
  return null;
}
