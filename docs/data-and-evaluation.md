# Data, splits, and evaluation protocol

## Source and labels

Use the annotated training images and Pascal VOC XML from RDD2022. Map classes in this fixed order: `D00` longitudinal crack, `D10` transverse crack, `D20` alligator crack, and `D40` pothole. Ignore unrelated labels only with an explicit conversion report; malformed boxes and missing images must be counted and reported. Convert valid boxes to normalized YOLO coordinates and render overlays for a human alignment check.

Raw data belongs under `data/raw/RDD2022/`; converted data and manifests belong under `data/processed/`. These paths are ignored by Git. The dataset is not present in this checkout yet; measured training or test results must not be fabricated.

## Split freeze

Before training or tuning, inventory labeled images and class counts per country. Choose and record a holdout country with adequate pothole coverage based on annotation counts only. Keep every image from that country out of training, validation, threshold selection, and other model decisions. Group by capture/drive identifier when available, then audit exact hashes and perceptual near-duplicates across splits. Split the remaining countries into training and validation groups. Save the seed, source paths or stable IDs, group IDs, country, hashes, and split version in a manifest. Do not change a frozen split after viewing holdout performance.

## Training comparison

Fine-tune the same small pretrained YOLO detector with the same data, initialization, augmentations, optimizer, epoch budget, batch policy, seed, and stopping rule at 640 and a higher input resolution (default 960). Record software versions, hardware, commands, configuration, checkpoints, and training duration. The comparison estimates the effect of the resolution change under this training setup; it does not by itself establish broad generalization.

## Threshold and final metrics

Choose one confidence threshold on validation predictions to meet a proposed budget of 25 false pothole detections per 100 images. Define a false detection as an unmatched predicted pothole under one-to-one matching at IoU >= 0.50. Freeze the threshold before evaluating the country holdout. Report the achieved validation rate and held-out rate, plus pothole recall at the frozen threshold. Also report AP by class and mAP across IoU thresholds 0.50:0.05:0.95, with the evaluation implementation and empty-class behavior specified.

Stratify pothole recall by object area using a stated size rule, and review representative false negatives and false positives. Report p50/p95 API latency under a stated concurrency and request count with hardware, preprocessing, model, and resolution. Do not claim a resolution benefit unless the matched comparison and measured latency support it.

## Results artifact contract

The API reads `reports/evaluation.json`. Before a valid held-out evaluation exists, publish `available: false` and null metric fields. A completed report uses the top-level fields `available`, `held_out_country`, `resolution`, `threshold`, `validation_false_detections_per_100`, `holdout_false_detections_per_100`, `pothole_recall`, `map_50_95`, `ap_by_class`, `resolution_comparison`, `latency_p50_ms`, `latency_p95_ms`, `model_version`, `split_version`, and `hardware` (a concise string). `ap_by_class` is a list of `{class_name, ap_50_95}` objects with numeric values or null. Preserve both 640 and higher-resolution outcomes in `resolution_comparison`, a list with one row per available resolution and those same threshold, pothole, AP, and latency fields, plus `latency_hardware`, `latency_request_count`, and `latency_concurrency` when latency has been measured. Keep detailed per-class/per-size counts, commands, hardware details, and provenance in companion reports. Do not put unverified or validation-only values in holdout fields.

## Current data status

The complete upstream archive is larger than the user's 100 MB fetch limit, so it is intentionally not downloaded automatically. The app, data tooling, and training/evaluation commands can be built now; empirical accuracy and latency remain blocked until the user supplies the dataset and a suitable compute environment.
