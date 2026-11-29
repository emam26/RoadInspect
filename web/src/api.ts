import type {
  Health,
  Inspection,
  InspectionList,
  InspectionSummary,
  ModelResults,
  Prediction,
  ReviewStatus,
} from "./types";

const configuredBase = import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "");
const API_BASE = configuredBase || "/api/v1";

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function apiPath(path: string): string {
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

export function assetUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) return path;
  if (/^https?:\/\//i.test(API_BASE)) {
    return new URL(path, `${API_BASE}/`).toString();
  }
  return path;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiPath(path), init);
  } catch {
    throw new ApiError("RoadInspect API could not be reached. Start the API and try again.", 0);
  }

  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string | { message?: string } };
      if (typeof body.detail === "string") message = body.detail;
      if (typeof body.detail === "object" && body.detail?.message) message = body.detail.message;
    } catch {
      // Keep the status message when the server did not return JSON.
    }
    throw new ApiError(message, response.status);
  }
  return (await response.json()) as T;
}

export function getHealth(): Promise<Health> {
  return request<Health>("/health");
}

export function getHistory(): Promise<InspectionList | InspectionSummary[]> {
  return request<InspectionList | InspectionSummary[]>("/inspections");
}

export function getInspection(id: string): Promise<Inspection> {
  return request<Inspection>(`/inspections/${encodeURIComponent(id)}`);
}

export function uploadInspection(file: File): Promise<Inspection> {
  const body = new FormData();
  body.append("file", file);
  return request<Inspection>("/inspections", { method: "POST", body });
}

export function getDemoSample(): Promise<Inspection> {
  return request<Inspection>("/demo/sample");
}

export function reviewPrediction(
  inspectionId: string,
  predictionId: string,
  decision: Exclude<ReviewStatus, "pending">,
): Promise<Prediction> {
  return request<Prediction>(
    `/inspections/${encodeURIComponent(inspectionId)}/predictions/${encodeURIComponent(predictionId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    },
  );
}

export function getModelResults(): Promise<ModelResults> {
  return request<ModelResults>("/model-results");
}
