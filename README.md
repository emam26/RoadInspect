# RoadInspect

RoadInspect is a road-maintenance inspection demo: upload an image, review suspected road defects, save decisions, and inspect held-out-country model results.

## Architecture

```mermaid
flowchart LR
  Inspector --> Web[React + TypeScript]
  Web --> API[FastAPI]
  API --> Model[Fine-tuned YOLO]
  API --> DB[(SQLite inspections and review decisions)]
  Eval[Training and evaluation scripts] --> Model
  Eval --> Results[Share-safe evaluation report]
  Web --> Results
```

See [architecture and API contract](docs/architecture.md) and [data and evaluation protocol](docs/data-and-evaluation.md).

## Current status

The repository is being scaffolded. RDD2022 and a fine-tuned model checkpoint are not included. Until those are supplied and trained, real-image inference and measured model results are unavailable; the review interface includes a clearly labeled deterministic fixture for demonstrating its controls.

## Dataset

Download RDD2022 from the [official dataset page](https://github.com/sekilab/RoadDamageDetector#dataset) and extract annotated country training data under `data/raw/RDD2022/`. Do not add raw data, weights, database files, credentials, or local uploads to Git. See the dataset page for its citation and licensing details.

## Development

Setup and training commands will be added as the API, data pipeline, and web client land. The target API contract is documented in [docs/architecture.md](docs/architecture.md).
