export type ReviewStatus = "pending" | "confirmed" | "dismissed";

export type Box = {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
};

export type Prediction = {
  prediction_id: string;
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: Box;
  review_status: ReviewStatus;
};

export type Inspection = {
  inspection_id: string;
  filename: string;
  created_at: string;
  width: number;
  height: number;
  model_version: string | null;
  source: "model" | "demo";
  is_demo?: boolean;
  image_url: string;
  predictions: Prediction[];
};

export type InspectionSummary = {
  inspection_id: string;
  filename: string;
  created_at: string;
  prediction_count: number;
  reviewed_count: number;
  source: "model" | "demo";
  image_url: string;
  is_demo?: boolean;
};

export type InspectionList = {
  items: InspectionSummary[];
  total: number;
};

export type ClassMetric = {
  class_name: string;
  ap_50_95: number | null;
};

export type ResolutionResult = {
  resolution: number | string | null;
  model_version: string | null;
  threshold: number | null;
  validation_false_detections_per_100: number | null;
  holdout_false_detections_per_100: number | null;
  pothole_recall: number | null;
  map_50_95: number | null;
  ap_by_class: ClassMetric[] | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  latency_hardware?: string | null;
  latency_request_count?: number | null;
  latency_concurrency?: number | null;
};

export type ModelResults = {
  available: boolean;
  message?: string | null;
  held_out_country: string | null;
  resolution: number | string | null;
  threshold: number | null;
  validation_false_detections_per_100: number | null;
  holdout_false_detections_per_100: number | null;
  pothole_recall: number | null;
  map_50_95: number | null;
  ap_by_class: ClassMetric[];
  resolution_comparison?: ResolutionResult[] | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  model_version: string | null;
  split_version: string | null;
  hardware: string | null;
};

export type Health = {
  status?: string;
  model_loaded: boolean;
  model_version?: string | null;
};
