# Architecture and API contract

## Components

- `web/`: responsive React and TypeScript inspection workspace, served separately during development.
- `api/`: FastAPI upload, inference, inspection history, reviewer decisions, and evaluation-results endpoints.
- `data/`: local-only RDD2022 source/converted data, trained weights, and SQLite database. Generated and private data are ignored by Git.
- `scripts/`: dataset conversion, split generation, training, evaluation, and latency measurement commands.

The browser sends an image to the API. The API validates and normalizes it, runs the configured road-damage detector, stores the inspection and prediction rows in SQLite, and returns pixel-coordinate boxes in the original image coordinate system. Review decisions are saved per prediction and can be reopened from inspection history.

## API v1

- `GET /api/v1/health`: service readiness, whether a detector is loaded, and the server-reported hardware string when available.
- `POST /api/v1/inspections` (`multipart/form-data`, field `file`): persist a validated upload and its predictions. Returns `inspection_id`, image dimensions, model version, `image_url`, and predictions with stable IDs, class, confidence, review status, and `bbox: {x1,y1,x2,y2}` in original-image pixel coordinates.
- `GET /api/v1/inspections`: recent inspection summaries.
- `GET /api/v1/inspections/{inspection_id}`: saved upload metadata, predictions, and review states.
- `GET /api/v1/inspections/{inspection_id}/image`: the saved, EXIF-normalized image for reopening a review.
- `PATCH /api/v1/inspections/{inspection_id}/predictions/{prediction_id}`: set the review decision to `confirmed` or `dismissed`.
- `GET /api/v1/model-results`: evaluation report, including the held-out country and measured metrics when available. Missing results are represented as unavailable, never as invented values.
- `GET /api/v1/demo/sample`: explicitly labeled deterministic UI fixture for trying review controls when no trained checkpoint is installed. Fixture output is not a model prediction and is excluded from evaluation; it includes `image_url`.
- `GET /api/v1/demo/sample-image`: static demo image aligned to the fixture boxes.

Uploaded image limit is 20 MiB. Accepted formats are JPEG and PNG. EXIF orientation is applied before inference; boxes are returned in the normalized image coordinate system used by the browser.

## Model loading

The API loads a fine-tuned Ultralytics YOLO checkpoint from `ROADINSPECT_MODEL_PATH` (default `data/models/best.pt`). It must not silently substitute a generic COCO model for road-damage inference. When no road-damage checkpoint exists, health reports `model_loaded: false` and real upload inference returns a clear service-unavailable response. The deterministic sample fixture remains usable for the review workflow.
