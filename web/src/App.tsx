import React from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  Clock3,
  CloudUpload,
  FileImage,
  Image as ImageIcon,
  Info,
  LoaderCircle,
  MapPinned,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import {
  assetUrl,
  getDemoSample,
  getHealth,
  getHistory,
  getInspection,
  getModelResults,
  reviewPrediction,
  uploadInspection,
} from "./api";
import type {
  Health,
  Inspection,
  InspectionSummary,
  ModelResults,
  Prediction,
  ResolutionResult,
  ReviewStatus,
} from "./types";

type View = "inspections" | "results";

const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png"];
const EMPTY_RESULTS: ModelResults = {
  available: false,
  message: "Evaluation results will appear here after the held-out-country benchmark is run.",
  held_out_country: null,
  resolution: null,
  threshold: null,
  validation_false_detections_per_100: null,
  holdout_false_detections_per_100: null,
  pothole_recall: null,
  map_50_95: null,
  ap_by_class: [],
  latency_p50_ms: null,
  latency_p95_ms: null,
  model_version: null,
  split_version: null,
  hardware: null,
};

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}

function safeHistory(payload: InspectionSummary[] | { items: InspectionSummary[] }): InspectionSummary[] {
  return Array.isArray(payload) ? payload : payload.items;
}

function dateLabel(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Just now";
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(date);
}

function pct(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(digits)}%`;
}

function fixed(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : value.toFixed(digits);
}

function displayStatus(status: ReviewStatus): string {
  return status === "pending" ? "Needs review" : status === "confirmed" ? "Confirmed" : "Dismissed";
}

function classTone(classId: number): string {
  return `tone-${((classId % 4) + 4) % 4}`;
}

function App() {
  const [view, setView] = React.useState<View>("inspections");
  const [mobileHistoryOpen, setMobileHistoryOpen] = React.useState(false);
  const [inspection, setInspection] = React.useState<Inspection | null>(null);
  const [history, setHistory] = React.useState<InspectionSummary[]>([]);
  const [health, setHealth] = React.useState<Health | null>(null);
  const [modelResults, setModelResults] = React.useState<ModelResults>(EMPTY_RESULTS);
  const [selectedId, setSelectedId] = React.useState<string | null>(null);
  const [loading, setLoading] = React.useState<"upload" | "sample" | "inspection" | null>(null);
  const [resultsLoading, setResultsLoading] = React.useState(false);
  const [historyLoading, setHistoryLoading] = React.useState(false);
  const [notice, setNotice] = React.useState<{ kind: "error" | "success"; text: string } | null>(null);
  const [preview, setPreview] = React.useState<{ url: string; filename: string } | null>(null);
  const [pendingDecisions, setPendingDecisions] = React.useState<string[]>([]);
  const uploadRef = React.useRef<HTMLInputElement>(null);
  const noticeRef = React.useRef<HTMLDivElement>(null);

  const selectedIndex = inspection?.predictions.findIndex((item) => item.prediction_id === selectedId) ?? -1;
  const selectedPrediction = selectedIndex >= 0 ? inspection?.predictions[selectedIndex] ?? null : null;

  const refreshHistory = React.useCallback(async () => {
    setHistoryLoading(true);
    try {
      const response = await getHistory();
      setHistory(safeHistory(response));
    } catch {
      // The connection banner communicates API availability; keep an empty history on first load.
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void refreshHistory();
    void getHealth().then(setHealth).catch(() => setHealth(null));
  }, [refreshHistory]);

  React.useEffect(() => {
    const url = preview?.url;
    return () => {
      if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
    };
  }, [preview?.url]);

  React.useEffect(() => {
    if (view !== "results") return;
    let active = true;
    setResultsLoading(true);
    getModelResults()
      .then((data) => {
        if (active) setModelResults({ ...EMPTY_RESULTS, ...data });
      })
      .catch((error: unknown) => {
        if (active) {
          setModelResults({ ...EMPTY_RESULTS, message: getErrorMessage(error) });
        }
      })
      .finally(() => {
        if (active) setResultsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [view]);

  React.useEffect(() => {
    if (!notice) return;
    noticeRef.current?.focus();
  }, [notice]);

  React.useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (!inspection || view !== "inspections" || inspection.predictions.length === 0) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest("input, textarea, select, [contenteditable='true']")) return;
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      event.preventDefault();
      const current = selectedIndex < 0 ? 0 : selectedIndex;
      const next = event.key === "ArrowRight"
        ? (current + 1) % inspection.predictions.length
        : (current - 1 + inspection.predictions.length) % inspection.predictions.length;
      setSelectedId(inspection.predictions[next].prediction_id);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [inspection, selectedIndex, view]);

  function clearPreview() {
    setPreview((current) => {
      if (current?.url.startsWith("blob:")) URL.revokeObjectURL(current.url);
      return null;
    });
  }

  async function handleUpload(file?: File) {
    if (!file) return;
    setNotice(null);
    if (!ALLOWED_TYPES.includes(file.type)) {
      setNotice({ kind: "error", text: "Choose a JPEG or PNG image." });
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setNotice({ kind: "error", text: "This image is larger than 20 MB. Choose a smaller file." });
      return;
    }

    clearPreview();
    const localUrl = URL.createObjectURL(file);
    setPreview({ url: localUrl, filename: file.name });
    setInspection(null);
    setSelectedId(null);
    setLoading("upload");
    try {
      const saved = await uploadInspection(file);
      clearPreview();
      setInspection(saved);
      setSelectedId(saved.predictions[0]?.prediction_id ?? null);
      setNotice({ kind: "success", text: "Image analyzed and inspection saved." });
      await refreshHistory();
      void getHealth().then(setHealth).catch(() => setHealth(null));
    } catch (error) {
      clearPreview();
      setNotice({ kind: "error", text: getErrorMessage(error) });
    } finally {
      setLoading(null);
      if (uploadRef.current) uploadRef.current.value = "";
    }
  }

  async function handleSample() {
    clearPreview();
    setNotice(null);
    setLoading("sample");
    try {
      const sample = await getDemoSample();
      setInspection(sample);
      setSelectedId(sample.predictions[0]?.prediction_id ?? null);
      setView("inspections");
      setNotice({ kind: "success", text: "Demo fixture loaded. Its findings are illustrative, not model predictions." });
      await refreshHistory();
    } catch (error) {
      setNotice({ kind: "error", text: getErrorMessage(error) });
    } finally {
      setLoading(null);
    }
  }

  async function openSavedInspection(id: string) {
    setNotice(null);
    setLoading("inspection");
    setView("inspections");
    setMobileHistoryOpen(false);
    clearPreview();
    try {
      const detail = await getInspection(id);
      setInspection(detail);
      setSelectedId(detail.predictions[0]?.prediction_id ?? null);
    } catch (error) {
      setNotice({ kind: "error", text: getErrorMessage(error) });
    } finally {
      setLoading(null);
    }
  }

  async function setDecision(prediction: Prediction, decision: Exclude<ReviewStatus, "pending">) {
    if (!inspection || pendingDecisions.includes(prediction.prediction_id)) return;
    const oldDecision = prediction.review_status;
    setPendingDecisions((items) => [...items, prediction.prediction_id]);
    setInspection((current) => current && ({
      ...current,
      predictions: current.predictions.map((item) => item.prediction_id === prediction.prediction_id
        ? { ...item, review_status: decision }
        : item),
    }));
    try {
      const saved = await reviewPrediction(inspection.inspection_id, prediction.prediction_id, decision);
      setInspection((current) => current && ({
        ...current,
        predictions: current.predictions.map((item) => item.prediction_id === saved.prediction_id ? saved : item),
      }));
      setNotice({ kind: "success", text: `Finding ${decision}. Your review is saved.` });
      await refreshHistory();
    } catch (error) {
      setInspection((current) => current && ({
        ...current,
        predictions: current.predictions.map((item) => item.prediction_id === prediction.prediction_id
          ? { ...item, review_status: oldDecision }
          : item),
      }));
      setNotice({ kind: "error", text: getErrorMessage(error) });
    } finally {
      setPendingDecisions((items) => items.filter((id) => id !== prediction.prediction_id));
    }
  }

  function moveSelection(delta: number) {
    if (!inspection || inspection.predictions.length === 0) return;
    const current = selectedIndex < 0 ? 0 : selectedIndex;
    const next = (current + delta + inspection.predictions.length) % inspection.predictions.length;
    setSelectedId(inspection.predictions[next].prediction_id);
  }

  const currentImage = inspection ? assetUrl(inspection.image_url) : preview?.url ?? null;
  const demoMode = Boolean(inspection?.is_demo || inspection?.source === "demo");

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileHistoryOpen ? "history-open" : ""}`}>
        <a className="brand" href="#workspace" onClick={(event) => event.preventDefault()} aria-label="RoadInspect home">
          <span className="brand-mark"><MapPinned size={21} strokeWidth={2.2} /></span>
          <span className="brand-copy"><strong>RoadInspect</strong><small>Field review workspace</small></span>
        </a>

        <div className="sidebar-label">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Main navigation">
          <button className={`nav-item ${view === "inspections" ? "active" : ""}`} aria-label="Inspections" onClick={() => setView("inspections")}>
            <ImageIcon size={18} /><span>Inspections</span><span className="nav-count">{history.length}</span>
          </button>
          <button className={`nav-item ${view === "results" ? "active" : ""}`} aria-label="Model results" onClick={() => setView("results")}>
            <Sparkles size={18} /><span>Model results</span>
          </button>
          <button className="mobile-history-trigger" aria-label="Recent reviews" aria-expanded={mobileHistoryOpen} onClick={() => setMobileHistoryOpen((open) => !open)}>
            <Clock3 size={17} />
          </button>
        </nav>

        <div className="sidebar-divider" />
        <div className="history-heading">
          <span className="sidebar-label">RECENT REVIEWS</span>
          <button className="icon-button subtle" onClick={() => void refreshHistory()} aria-label="Refresh history" title="Refresh history">
            <RefreshCw size={14} className={historyLoading ? "spin" : ""} />
          </button>
        </div>
        <div className="history-list" aria-label="Inspection history">
          {history.length === 0 ? (
            <p className="history-empty">Saved inspections will show up here.</p>
          ) : history.slice(0, 7).map((item) => (
            <button
              key={item.inspection_id}
              className={`history-item ${inspection?.inspection_id === item.inspection_id ? "selected" : ""}`}
              onClick={() => void openSavedInspection(item.inspection_id)}
              title={`Reopen ${item.filename}`}
            >
              <span className="history-thumb"><FileImage size={15} /></span>
              <span className="history-text"><strong>{item.filename}</strong><small>{dateLabel(item.created_at)}</small></span>
              {(item.is_demo || item.source === "demo") && <span className="mini-demo">DEMO</span>}
            </button>
          ))}
        </div>

        <div className="sidebar-foot">
          <div className={`api-indicator ${health ? "online" : "offline"}`}>
            <span className="status-dot" />
            <span>{health ? (health.model_loaded ? "Detector ready" : "API connected · no model") : "API not connected"}</span>
          </div>
          <div className="profile-row">
            <span className="profile-avatar">RI</span>
            <span><strong>Inspector</strong><small>Road maintenance</small></span>
            <ChevronDown size={15} className="profile-caret" />
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb"><span>RoadInspect</span><span className="crumb-sep">/</span><strong>{view === "inspections" ? "Inspections" : "Model results"}</strong></div>
          <div className="topbar-right">
            <span className="secure-badge"><ShieldCheck size={15} /> Local review data</span>
            <span className="top-avatar" aria-label="Inspector">RI</span>
          </div>
        </header>

        <div className="page-content">
          {view === "inspections" ? (
            <>
              <section className="page-heading">
                <div>
                  <div className="eyebrow"><span className="eyebrow-line" /> ROAD CONDITION REVIEW</div>
                  <h1>Inspection workspace</h1>
                  <p>Review detected road damage and save decisions for each finding.</p>
                </div>
                <div className="heading-actions">
                  <input
                    ref={uploadRef}
                    type="file"
                    accept="image/jpeg,image/png,.jpg,.jpeg,.png"
                    className="sr-only"
                    aria-label="Choose a road image"
                    onChange={(event) => void handleUpload(event.target.files?.[0])}
                  />
                  <button className="button button-secondary" onClick={() => uploadRef.current?.click()} disabled={loading !== null}>
                    <CloudUpload size={17} /> Upload photo
                  </button>
                  <button className="button button-primary" onClick={() => void handleSample()} disabled={loading !== null}>
                    {loading === "sample" ? <LoaderCircle size={17} className="spin" /> : <Sparkles size={16} />}
                    Try a sample
                  </button>
                </div>
              </section>

              {notice && (
                <div ref={noticeRef} tabIndex={-1} role={notice.kind === "error" ? "alert" : "status"} className={`notice ${notice.kind}`}>
                  {notice.kind === "error" ? <AlertCircle size={17} /> : <CheckCircle2 size={17} />}
                  <span>{notice.text}</span>
                  <button className="icon-button notice-close" onClick={() => setNotice(null)} aria-label="Dismiss message"><X size={16} /></button>
                </div>
              )}

              {loading === "inspection" && !inspection ? (
                <div className="loading-panel"><LoaderCircle size={25} className="spin" /><span>Reopening saved inspection…</span></div>
              ) : preview && !inspection ? (
                <section className="processing-card">
                  <div className="processing-image"><img src={preview.url} alt="Selected road image" /></div>
                  <div className="processing-copy">
                    <span className="processing-icon"><LoaderCircle size={18} className="spin" /></span>
                    <div><strong>Analyzing {preview.filename}</strong><small>Uploading image and waiting for detector results…</small></div>
                  </div>
                </section>
              ) : inspection ? (
                <InspectionWorkspace
                  inspection={inspection}
                  imageSrc={currentImage ?? ""}
                  demoMode={demoMode}
                  selectedId={selectedId}
                  selectedPrediction={selectedPrediction}
                  selectedIndex={selectedIndex}
                  pendingDecisions={pendingDecisions}
                  onSelect={setSelectedId}
                  onDecision={(prediction, decision) => void setDecision(prediction, decision)}
                  onMove={moveSelection}
                  onNewUpload={() => uploadRef.current?.click()}
                />
              ) : (
                <EmptyWorkspace onUpload={() => uploadRef.current?.click()} onSample={() => void handleSample()} loading={loading === "sample"} />
              )}

              <footer className="page-foot"><span><Info size={14} /> Findings support inspection; confirm each item before recording a maintenance decision.</span><span>Accepted formats: JPG, PNG · Max 20 MB</span></footer>
            </>
          ) : (
            <ModelResultsView results={modelResults} loading={resultsLoading} onBack={() => setView("inspections")} />
          )}
        </div>
      </main>
    </div>
  );
}

function EmptyWorkspace({ onUpload, onSample, loading }: { onUpload: () => void; onSample: () => void; loading: boolean }) {
  return (
    <section className="welcome-card">
      <div className="welcome-illustration">
        <div className="illustration-sun" />
        <div className="illustration-hill hill-back" />
        <div className="illustration-hill hill-front" />
        <div className="illustration-road"><span /><span /><span /></div>
        <div className="illustration-pin"><MapPinned size={23} /></div>
        <div className="illustration-box" />
      </div>
      <div className="welcome-content">
        <span className="welcome-kicker">A clear view of every road</span>
        <h2>Start a road review</h2>
        <p>Upload a road photo to inspect suspected damage, or open a labeled sample to explore the review workflow.</p>
        <div className="welcome-actions">
          <button className="button button-primary" onClick={onUpload}><CloudUpload size={17} /> Upload photo</button>
          <button className="button button-secondary" onClick={onSample} disabled={loading}>{loading ? <LoaderCircle size={17} className="spin" /> : <Sparkles size={16} />} Try a sample</button>
        </div>
        <div className="welcome-hint"><ShieldCheck size={15} /> Reviews are saved locally in this demo workspace.</div>
      </div>
    </section>
  );
}

function InspectionWorkspace({
  inspection,
  imageSrc,
  demoMode,
  selectedId,
  selectedPrediction,
  selectedIndex,
  pendingDecisions,
  onSelect,
  onDecision,
  onMove,
  onNewUpload,
}: {
  inspection: Inspection;
  imageSrc: string;
  demoMode: boolean;
  selectedId: string | null;
  selectedPrediction: Prediction | null;
  selectedIndex: number;
  pendingDecisions: string[];
  onSelect: (id: string) => void;
  onDecision: (prediction: Prediction, decision: Exclude<ReviewStatus, "pending">) => void;
  onMove: (delta: number) => void;
  onNewUpload: () => void;
}) {
  const confirmed = inspection.predictions.filter((item) => item.review_status === "confirmed").length;
  const dismissed = inspection.predictions.filter((item) => item.review_status === "dismissed").length;
  const needsReview = inspection.predictions.length - confirmed - dismissed;

  return (
    <>
      <div className="inspection-meta-row">
        <div className="inspection-file">
          <span className="file-icon"><FileImage size={18} /></span>
          <div><strong title={inspection.filename}>{inspection.filename}</strong><small>{inspection.width} × {inspection.height} px <span className="meta-dot">·</span> {dateLabel(inspection.created_at)}</small></div>
        </div>
        <div className="inspection-meta-right">
          {demoMode ? <span className="demo-badge"><Sparkles size={13} /> Demo fixture</span> : <span className="model-badge"><CheckCircle2 size={13} /> {inspection.model_version || "Detector result"}</span>}
          <button className="button button-secondary compact" onClick={onNewUpload}><CloudUpload size={15} /> New image</button>
        </div>
      </div>

      {demoMode && <div className="demo-disclaimer"><Info size={15} /><span>Illustrative sample findings for exploring review controls. These are not model predictions and are excluded from model evaluation.</span></div>}

      <div className="inspection-grid">
        <section className="panel image-panel" aria-label="Inspection image and detections">
          <div className="panel-header">
            <div><h2>Image review</h2><p>Select a box or finding to inspect it.</p></div>
            <div className="image-panel-actions"><span className="image-size"><ImageIcon size={14} /> Original image</span></div>
          </div>
          <ImageCanvas
            src={imageSrc}
            filename={inspection.filename}
            width={inspection.width}
            height={inspection.height}
            predictions={inspection.predictions}
            selectedId={selectedId}
            onSelect={onSelect}
          />
          <div className="image-legend">
            <span><i className="legend-dot pending" /> Needs review</span><span><i className="legend-dot confirmed" /> Confirmed</span><span><i className="legend-dot dismissed" /> Dismissed</span>
          </div>
        </section>

        <section className="panel findings-panel" aria-label="Detection findings">
          <div className="panel-header findings-head">
            <div><h2>Findings <span className="count-pill">{inspection.predictions.length}</span></h2><p>Review each suspected defect.</p></div>
            <button className="icon-button" aria-label="Finding navigation help" title="Use the left and right arrow keys to move between findings"><Info size={17} /></button>
          </div>
          <div className="review-summary">
            <span><i className="summary-dot needs" /> {needsReview} to review</span>
            <span><i className="summary-dot done" /> {confirmed + dismissed} reviewed</span>
          </div>
          {inspection.predictions.length === 0 ? (
            <div className="no-findings"><span className="no-findings-icon"><CheckCircle2 size={21} /></span><strong>No findings returned</strong><p>The detector did not report any suspected damage in this image.</p></div>
          ) : (
            <div className="findings-list">
              {inspection.predictions.map((prediction, index) => (
                <FindingCard
                  key={prediction.prediction_id}
                  prediction={prediction}
                  index={index}
                  active={prediction.prediction_id === selectedId}
                  pending={pendingDecisions.includes(prediction.prediction_id)}
                  onSelect={() => onSelect(prediction.prediction_id)}
                  onDecision={(decision) => onDecision(prediction, decision)}
                />
              ))}
            </div>
          )}
          <div className="findings-footer">
            <div className="finding-navigation">
              <button className="icon-button" disabled={inspection.predictions.length < 2} onClick={() => onMove(-1)} aria-label="Previous finding"><ArrowLeft size={16} /></button>
              <span>{selectedIndex >= 0 ? `${selectedIndex + 1} of ${inspection.predictions.length}` : `0 of ${inspection.predictions.length}`}</span>
              <button className="icon-button" disabled={inspection.predictions.length < 2} onClick={() => onMove(1)} aria-label="Next finding"><ArrowRight size={16} /></button>
            </div>
            <span className="keyboard-hint"><kbd>←</kbd><kbd>→</kbd> to navigate</span>
          </div>
          {selectedPrediction && <div className="selection-caption">Selected: {selectedPrediction.class_name} · {pct(selectedPrediction.confidence)} confidence</div>}
        </section>
      </div>

      <div className="review-note"><Info size={15} /><span>Review decisions are saved with this inspection and can be reopened from Recent Reviews.</span></div>
    </>
  );
}

function ImageCanvas({
  src,
  filename,
  width,
  height,
  predictions,
  selectedId,
  onSelect,
}: {
  src: string;
  filename: string;
  width: number;
  height: number;
  predictions: Prediction[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const viewportRef = React.useRef<HTMLDivElement>(null);
  const [availableWidth, setAvailableWidth] = React.useState(900);
  const [imageError, setImageError] = React.useState(false);

  React.useEffect(() => {
    const element = viewportRef.current;
    if (!element) return;
    const update = () => setAvailableWidth(element.clientWidth || 900);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  React.useEffect(() => setImageError(false), [src]);
  const ratio = width > 0 && height > 0 ? width / height : 4 / 3;
  const maxHeight = Math.max(260, window.innerHeight * 0.57);
  const scale = Math.min(availableWidth / (width || 1280), maxHeight / (height || 720), 1);
  const canvasWidth = Math.max(1, Math.round((width || 1280) * scale));
  const canvasHeight = Math.max(1, Math.round((height || 720) * scale));

  return (
    <div className="image-viewport" ref={viewportRef}>
      {imageError ? (
        <div className="image-unavailable"><ImageIcon size={28} /><strong>Image could not be displayed</strong><span>Check the saved image URL or upload a new photo.</span></div>
      ) : (
        <div className="image-canvas" style={{ width: canvasWidth, height: canvasHeight, aspectRatio: ratio }}>
          <img src={src} alt={`Road inspection: ${filename}`} onError={() => setImageError(true)} />
          <div className="box-overlay" aria-label="Detection bounding boxes">
            {predictions.map((prediction, index) => {
              const { x1, y1, x2, y2 } = prediction.bbox;
              const left = Math.max(0, Math.min(100, (x1 / (width || 1)) * 100));
              const top = Math.max(0, Math.min(100, (y1 / (height || 1)) * 100));
              const boxWidth = Math.max(0.5, Math.min(100 - left, ((x2 - x1) / (width || 1)) * 100));
              const boxHeight = Math.max(0.5, Math.min(100 - top, ((y2 - y1) / (height || 1)) * 100));
              return (
                <button
                  type="button"
                  className={`detection-box ${classTone(prediction.class_id)} ${prediction.prediction_id === selectedId ? "selected" : ""} status-${prediction.review_status}`}
                  style={{ left: `${left}%`, top: `${top}%`, width: `${boxWidth}%`, height: `${boxHeight}%` }}
                  key={prediction.prediction_id}
                  onClick={() => onSelect(prediction.prediction_id)}
                  aria-label={`Select finding ${index + 1}: ${prediction.class_name}, ${pct(prediction.confidence)} confidence`}
                  title={`${prediction.class_name} · ${pct(prediction.confidence)}`}
                >
                  <span className="box-label">{prediction.class_name}</span>
                  <span className="box-number">{index + 1}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}
      {!imageError && predictions.length === 0 && <div className="image-empty-chip"><CheckCircle2 size={14} /> No detections</div>}
    </div>
  );
}

function FindingCard({
  prediction,
  index,
  active,
  pending,
  onSelect,
  onDecision,
}: {
  prediction: Prediction;
  index: number;
  active: boolean;
  pending: boolean;
  onSelect: () => void;
  onDecision: (decision: Exclude<ReviewStatus, "pending">) => void;
}) {
  return (
    <article className={`finding-card ${active ? "active" : ""} ${prediction.review_status !== "pending" ? "reviewed" : ""}`}>
      <button className="finding-select" onClick={onSelect} aria-pressed={active}>
        <span className={`finding-number ${classTone(prediction.class_id)}`}>{String(index + 1).padStart(2, "0")}</span>
        <span className="finding-main">
          <span className="finding-title-row"><strong>{prediction.class_name}</strong><span className={`review-status status-${prediction.review_status}`}>{displayStatus(prediction.review_status)}</span></span>
          <span className="finding-confidence">Confidence <strong>{pct(prediction.confidence)}</strong></span>
        </span>
        {active ? <span className="active-mark" /> : null}
      </button>
      {prediction.review_status === "pending" ? (
        <div className="finding-actions">
          <button className="decision-button confirm" onClick={() => onDecision("confirmed")} disabled={pending}>
            {pending ? <LoaderCircle size={14} className="spin" /> : <Check size={14} />} Confirm
          </button>
          <button className="decision-button dismiss" onClick={() => onDecision("dismissed")} disabled={pending}>
            <X size={14} /> Dismiss
          </button>
        </div>
      ) : (
        <div className="finding-reviewed-note"><CheckCircle2 size={13} /> Review saved · {displayStatus(prediction.review_status)}</div>
      )}
    </article>
  );
}

function ModelResultsView({ results, loading, onBack }: { results: ModelResults; loading: boolean; onBack: () => void }) {
  return (
    <>
      <section className="page-heading results-heading">
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> EVALUATION</div>
          <h1>Model results</h1>
          <p>Held-out-country performance and the latency cost of higher-resolution inference.</p>
        </div>
        <button className="button button-secondary" onClick={onBack}><ArrowLeft size={16} /> Back to inspections</button>
      </section>

      {loading ? (
        <div className="loading-panel"><LoaderCircle size={25} className="spin" /><span>Loading evaluation report…</span></div>
      ) : !results.available ? (
        <section className="results-empty panel">
          <div className="results-empty-icon"><Sparkles size={23} /></div>
          <span className="eyebrow centered"><span className="eyebrow-line" /> MEASURED RESULTS ONLY</span>
          <h2>Evaluation report not available yet</h2>
          <p>{results.message || "Run the benchmark on the frozen country holdout to publish measured results here."}</p>
          <div className="results-prerequisites">
            <div><span className="prereq-step">01</span><span><strong>Prepare and freeze data splits</strong><small>Country holdout, grouped split, and duplicate audit</small></span></div>
            <div><span className="prereq-step">02</span><span><strong>Train and compare both resolutions</strong><small>Same model and settings at 640 px and higher resolution</small></span></div>
            <div><span className="prereq-step">03</span><span><strong>Evaluate once on the held-out country</strong><small>Threshold selected on validation data only</small></span></div>
          </div>
          <div className="results-honesty"><Info size={15} /> No accuracy or latency values are shown until they are measured.</div>
        </section>
      ) : (
        <ResultsDashboard results={results} />
      )}
    </>
  );
}

function ResultsDashboard({ results }: { results: ModelResults }) {
  return (
    <div className="results-dashboard">
      <section className="holdout-banner">
        <span className="holdout-icon"><MapPinned size={20} /></span>
        <div><span className="holdout-label">FINAL GEOGRAPHIC HOLDOUT</span><strong>{results.held_out_country || "Country not reported"}</strong></div>
        <div className="holdout-details"><span>Input size <strong>{results.resolution ? `${results.resolution}px` : "—"}</strong></span><span>Model <strong>{results.model_version || "—"}</strong></span><span>Split <strong>{results.split_version || "—"}</strong></span></div>
      </section>

      <ResolutionComparison rows={results.resolution_comparison ?? []} />

      <section className="metric-grid" aria-label="Held-out-country metrics">
        <MetricCard label="Pothole recall" value={pct(results.pothole_recall)} note="At frozen validation threshold" tone="blue" icon={<CheckCircle2 size={17} />} />
        <MetricCard label="mAP · 0.50–0.95" value={pct(results.map_50_95)} note="Mean across four damage classes" tone="purple" icon={<Sparkles size={17} />} />
        <MetricCard label="False detections" value={fixed(results.holdout_false_detections_per_100)} suffix="/ 100 images" note="Potholes, IoU ≥ 0.50 matching" tone="orange" icon={<AlertCircle size={17} />} />
        <MetricCard label="p95 API latency" value={fixed(results.latency_p95_ms)} suffix="ms" note={results.latency_p50_ms === null ? "Measured under reported load" : `p50 ${fixed(results.latency_p50_ms)} ms`} tone="green" icon={<Clock3 size={17} />} />
      </section>

      <section className="results-lower-grid">
        <div className="panel ap-panel">
          <div className="panel-header"><div><h2>Average precision by class</h2><p>Held-out-country AP across IoU 0.50–0.95.</p></div><span className="table-pill">4 classes</span></div>
          {results.ap_by_class.length ? <div className="ap-table">
            {results.ap_by_class.map((row) => <div className="ap-row" key={row.class_name}><span>{row.class_name}</span><div className="ap-bar"><i style={{ width: `${Math.max(0, Math.min(100, (row.ap_50_95 ?? 0) * 100))}%` }} /></div><strong>{pct(row.ap_50_95)}</strong></div>)}
          </div> : <div className="table-unavailable">Per-class AP was not included in this report.</div>}
        </div>
        <div className="panel threshold-panel">
          <div className="panel-header"><div><h2>Threshold & context</h2><p>Validation policy and benchmark environment.</p></div></div>
          <div className="threshold-value"><span>Frozen confidence threshold</span><strong>{results.threshold === null ? "—" : results.threshold.toFixed(2)}</strong></div>
          <div className="threshold-row"><span>Validation FP / 100 images</span><strong>{fixed(results.validation_false_detections_per_100)}</strong></div>
          <div className="threshold-row"><span>Holdout FP / 100 images</span><strong>{fixed(results.holdout_false_detections_per_100)}</strong></div>
          <div className="threshold-row"><span>Hardware</span><strong className="hardware-value">{results.hardware || "Not reported"}</strong></div>
          <div className="results-footnote"><Info size={14} /> Interpret the single-country result as evidence for that domain only.</div>
        </div>
      </section>
    </div>
  );
}

function resolutionLabel(value: ResolutionResult["resolution"]): string {
  if (typeof value === "number") return `${value}px`;
  if (typeof value === "string" && value.trim()) return /px$/i.test(value.trim()) ? value.trim() : `${value.trim()} px`;
  return "Resolution not reported";
}

function ResolutionComparison({ rows }: { rows: ResolutionResult[] }) {
  const reportedRows = rows.filter((row): row is ResolutionResult => Boolean(row));
  return (
    <section className="panel resolution-panel" aria-label="Resolution comparison">
      <div className="panel-header">
        <div><h2>Resolution comparison</h2><p>Reported results for the 640 px and higher-resolution training runs.</p></div>
        {reportedRows.length > 0 && <span className="table-pill">{reportedRows.length} {reportedRows.length === 1 ? "configuration" : "configurations"}</span>}
      </div>

      {reportedRows.length === 0 ? (
        <div className="resolution-empty"><Info size={16} /><span>No resolution comparison is included in this evaluation report.</span></div>
      ) : (
        <>
          {reportedRows.length === 1 && <div className="resolution-note"><Info size={14} /> One configuration is reported. Both runs are needed for a 640 px vs higher-resolution comparison.</div>}
          <div className="resolution-cards">
            {reportedRows.map((row, index) => (
              <ResolutionCard key={`${row.resolution ?? "unknown"}-${row.model_version ?? index}-${index}`} row={row} index={index} />
            ))}
          </div>
          {reportedRows.length > 1 && <div className="resolution-note neutral"><Info size={14} /> Values are shown as reported; this view does not rank the configurations.</div>}
        </>
      )}
    </section>
  );
}

function ResolutionCard({ row, index }: { row: ResolutionResult; index: number }) {
  const apRows = row.ap_by_class ?? [];
  return (
    <article className="resolution-card">
      <div className="resolution-card-heading">
        <div><span className="resolution-size">{resolutionLabel(row.resolution)}</span><span className="resolution-version">{row.model_version || "Model version not reported"}</span></div>
        <span className="run-index">RUN {String(index + 1).padStart(2, "0")}</span>
      </div>
      <div className="resolution-metrics">
        <ResolutionMetric label="Pothole recall" value={pct(row.pothole_recall)} />
        <ResolutionMetric label="mAP · 0.50–0.95" value={pct(row.map_50_95)} />
        <ResolutionMetric label="Holdout FP / 100" value={fixed(row.holdout_false_detections_per_100)} />
        <ResolutionMetric label="Latency p50 / p95" value={formatLatency(row.latency_p50_ms, row.latency_p95_ms)} />
      </div>
      <div className="resolution-context">
        <span>Threshold <strong>{row.threshold == null ? "—" : row.threshold.toFixed(2)}</strong></span>
        <span>Validation FP / 100 <strong>{fixed(row.validation_false_detections_per_100)}</strong></span>
      </div>
      {(row.latency_hardware != null || row.latency_request_count != null || row.latency_concurrency != null) && (
        <div className="resolution-load-context">
          <span>Latency hardware <strong>{row.latency_hardware || "Not reported"}</strong></span>
          <span>Requests <strong>{row.latency_request_count ?? "—"}</strong></span>
          <span>Concurrency <strong>{row.latency_concurrency ?? "—"}</strong></span>
        </div>
      )}
      <div className="resolution-ap">
        <span className="resolution-ap-label">AP by class · 0.50–0.95</span>
        {apRows.length > 0 ? (
          <div className="resolution-ap-list">
            {apRows.map((metric) => <span className="resolution-ap-chip" key={metric.class_name}>{metric.class_name}<strong>{pct(metric.ap_50_95)}</strong></span>)}
          </div>
        ) : <span className="resolution-ap-missing">Not reported</span>}
      </div>
    </article>
  );
}

function formatLatency(p50: number | null, p95: number | null): string {
  if (p50 == null && p95 == null) return "—";
  return `${fixed(p50)} / ${fixed(p95)} ms`;
}

function ResolutionMetric({ label, value }: { label: string; value: string }) {
  return <div className="resolution-metric"><span>{label}</span><strong>{value}</strong></div>;
}

function MetricCard({ label, value, suffix, note, tone, icon }: { label: string; value: string; suffix?: string; note: string; tone: string; icon: React.ReactNode }) {
  return <div className={`metric-card metric-${tone}`}><span className="metric-icon">{icon}</span><span className="metric-label">{label}</span><div className="metric-value">{value}{suffix && value !== "—" && <small>{suffix}</small>}</div><span className="metric-note">{note}</span></div>;
}

export default App;
