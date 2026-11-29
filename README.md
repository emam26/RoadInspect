# RoadInspect

RoadInspect is a road-maintenance inspection demo: upload a photo, review suspected road defects, save decisions, and inspect results on a country held out from training and threshold selection.

## Architecture

```mermaid
flowchart LR
  Inspector --> Web[React + TypeScript]
  Web --> API[FastAPI]
  API --> Model[Fine-tuned YOLO]
  API --> DB[(SQLite inspections and review decisions)]
  Eval[Data, training, and evaluation scripts] --> Model
  Eval --> Results[Versioned evaluation reports]
  Results --> API
```

See [architecture and API contract](docs/architecture.md), [data and evaluation protocol](docs/data-and-evaluation.md), and [web setup](web/README.md).

## Current status

The source code and review workflow are implemented. RDD2022 is not included, and no RoadInspect checkpoint or measured benchmark is available yet. The API reports model inference as unavailable until a fine-tuned four-class checkpoint is installed; the **Try a sample** fixture is a labeled illustration, not model output. The Model results page stays empty until a real held-out evaluation report exists.

## Download and prepare RDD2022

Get the dataset from the [official RDD2022 page](https://github.com/sekilab/RoadDamageDetector#dataset). The archive is too large for automatic download in this task, so download and extract it yourself under `data/raw/RDD2022/`. Keep raw data, local uploads, databases, and model weights out of Git.

From the repository root in PowerShell, inspect class and country coverage before choosing a holdout:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r api/requirements.txt
.\.venv\Scripts\python.exe scripts/roadinspect_data.py inventory --root data/raw/RDD2022
```

Choose a country with enough annotated potholes from the inventory, then freeze the split. Keep the chosen country untouched until the final evaluation. Set the values below from the inventory output:

```powershell
$holdoutCountry = Read-Host 'Holdout country from inventory'
$minimumPotholes = [int](Read-Host 'Minimum pothole count for this holdout')
.\.venv\Scripts\python.exe scripts/roadinspect_data.py freeze-split `
  --root data/raw/RDD2022 `
  --holdout-country $holdoutCountry `
  --min-holdout-potholes $minimumPotholes `
  --min-validation-pothole-images 20
.\.venv\Scripts\python.exe scripts/roadinspect_data.py convert
```

Inspect overlays in `data/processed/overlays/` before training. The frozen manifest records the country, image hashes, grouping, split version, and duplicate audit. The split command refuses to overwrite an existing manifest.

## Train and evaluate

Install the Python dependencies above, then run the same small YOLO model and training settings at both resolutions:

```powershell
.\.venv\Scripts\python.exe scripts/train.py --imgsz 640 --model yolo11n.pt --device auto
.\.venv\Scripts\python.exe scripts/train.py --imgsz 960 --model yolo11n.pt --device auto
```

The first training run may fetch the small pretrained YOLO weights. Select a separate validation threshold for each checkpoint; the holdout is used only after that threshold is frozen:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --split val --imgsz 640 --model data/models/rdd2022_yolo11n_640.pt
.\.venv\Scripts\python.exe scripts/evaluate.py --split test --imgsz 640 --model data/models/rdd2022_yolo11n_640.pt --threshold-report reports/validation_threshold_640.json
.\.venv\Scripts\python.exe scripts/evaluate.py --split val --imgsz 960 --model data/models/rdd2022_yolo11n_960.pt
.\.venv\Scripts\python.exe scripts/evaluate.py --split test --imgsz 960 --model data/models/rdd2022_yolo11n_960.pt --threshold-report reports/validation_threshold_960.json
```

Detailed per-resolution metrics, predictions, false-positive/false-negative examples, and small/large pothole recall are saved under `reports/`. The API reads `reports/evaluation.json`; the UI shows both resolutions when available. Evaluation reports contain real values only after those commands complete on the supplied data.

For Windows/NVIDIA GPU use, install the CUDA-enabled PyTorch build suited to your driver using the [official PyTorch installer](https://pytorch.org/get-started/locally/). For the verified Python 3.11 setup in this workspace, the CUDA 12.6 build is:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu126 torch==2.14.0 torchvision==0.29.0
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

CPU PyTorch also works, but training will be slower.

## Run the app

Start the API from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir api --reload
```

In a second PowerShell window:

```powershell
Set-Location web
npm ci
Copy-Item .env.example .env
npm run dev
```

Open the Vite URL shown in the terminal. The API runs on `http://127.0.0.1:8000` by default and the web dev server proxies `/api` to it. To run real inference, set the checkpoint and matching resolution before starting the API:

```powershell
$env:ROADINSPECT_MODEL_PATH = 'data/models/rdd2022_yolo11n_640.pt'
$env:ROADINSPECT_IMAGE_SIZE = '640'
```

To measure full upload and inference latency, use representative JPEG/PNG inputs from the held-out split and the matching loaded model:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_api.py --resolution 640 --images data/processed/rdd2022/images/test/example.jpg --requests 100 --concurrency 4
```

Repeat with the 960 checkpoint and `--resolution 960`. The report records successful request counts, nearest-rank p50/p95, concurrency, server hardware, model version, and input dimensions. It only merges latency into a matching evaluation report.

## Two-minute walkthrough

1. Open the inspection workspace and choose **Try a sample**. Point out that the two findings and road illustration are explicitly labeled as a demo fixture.
2. Select each box and finding, use the left/right arrow keys, confirm the pothole illustration, and dismiss the crack illustration.
3. Reopen the saved review from Recent Reviews and show that both decisions persisted.
4. Open **Model results**. With no dataset-trained checkpoint, the honest state explains that measured results are unavailable. Once RDD2022 is supplied and the benchmark is run, this page identifies the holdout country and displays both resolutions and the measured accuracy/latency trade-off.

The fixture demonstrates the workflow only; it must not be described as a correct detector output or as benchmark evidence.

## Checks

```powershell
Push-Location api
..\.venv\Scripts\python.exe -m pytest -q tests
Pop-Location
python scripts/selfcheck.py
Push-Location web
npm run build
npm audit
Pop-Location
```
