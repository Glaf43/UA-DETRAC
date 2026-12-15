# UA-DETRAC vehicle detection with YOLO26

Vehicle detection on UA-DETRAC with Ultralytics YOLO26, comparing stock model sizes with DINOv3 and DINOv3-ConvNeXt backbones. Best result: **YOLO26-S + DINOv3-ConvNeXt scores 0.562 mAP50-95 at 26.7 ms/img**, versus 0.442 for stock YOLO26-L. See [Results](#results).

Five parts, run in order. Put all the files in the same folder.

| Part | Script | What it does |
|---|---|---|
| 1. Data processing | `prepare_data.py` | DETRAC XML → YOLO labels; train/val split by sequence (stratified by weather); frame stride; blacks out ignored regions; writes `dataset.yaml` + `sequences.csv` |
| 2. Model training | `train.py` | Fine-tunes a COCO-pretrained Ultralytics YOLO (default `yolo26s.pt`, 960 px) |
| 3. Evaluation | `evaluate.py` | Test-set mAP50, mAP@0.7 (DETRAC protocol), mAP50-95, **class-agnostic AP@0.7**, per-class, per-weather, speed, sample images |
| 4. Inference benchmark | `benchmark.py` | Latency / throughput across export formats (PyTorch, ONNX, TensorRT, OpenVINO, …), precisions (FP32/FP16/INT8) and devices; merges results from several machines |
| 5. Knowledge distillation | `distill.py` | Trains a small student (default `yolo26s.pt`) guided by a larger teacher trained in part 2; `--check` tests whether a teacher/student pair is compatible |
| Cloud (GCP) | `gcp/` | Runs parts 2–5 as Vertex AI jobs on an NVIDIA L4, registers models in the Vertex AI Model Registry, serves the student on Cloud Run — see [Deploy on Google Cloud](#deploy-on-google-cloud) |

`common.py` holds the shared XML parser and class list.

## Results

Seven models, all scored with part 3 on the same UA-DETRAC test split at 960 px: 11,268 images (2,426 sunny, 2,565 cloudy, 2,580 rainy, 3,697 night). The models are the stock YOLO26 family (n / s / m / L), YOLO26-L with a DINOv3 ViT backbone, and YOLO26-L and YOLO26-S with a DINOv3-ConvNeXt backbone.

### Summary

- **Best model: YOLO26-S + DINOv3-ConvNeXt.** It scores mAP50-95 **0.562** and AP70-agnostic **0.805** at **26.7 ms/img**. That matches YOLO26-L + DINOv3-ConvNeXt (0.561) while running 3.8 ms faster, and beats stock YOLO26-L (0.442) by 12 points.
- **The backbone matters far more than the detector size.** Scaling the stock model from n to L adds 3.3 points of mAP50-95 for about 9× the inference time. Swapping the DINOv3-ConvNeXt backbone into s adds 13.3 points for about 2× the time. With the ConvNeXt backbone, S and L score the same, so the backbone accounts for most of the cost and all of the gain.
- **The bottleneck is classification, not localization.** For the stock models, class-agnostic AP50-95 stays between 0.588 and 0.601 at every size, but the class-aware score is 15–18 points lower, mostly from car ↔ van confusion. The ConvNeXt backbone cuts that gap to about 8 points.
- **The ConvNeXt backbone handles bad weather far better.** For stock models, night and rain are the weakest conditions (0.33–0.41 mAP50-95), and a bigger model doesn't fix them. Both ConvNeXt models score 0.54–0.55 at night and in rain.
- **The DINOv3 ViT backbone gives no overall gain.** It improves night results a lot (+14.5 points over stock L) but loses ground in sunny, cloudy and rainy conditions.

![Accuracy vs. speed](detrac_results/figures/speed_vs_accuracy.png)

### Overall (class-aware)

| Model | mAP50 | mAP70 | mAP50-95 | AP70-agn | Precision | Recall | Inference (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26-n | 0.588 | 0.515 | 0.409 | 0.745 | 0.711 | 0.527 | **4.8** |
| YOLO26-s | 0.597 | 0.534 | 0.429 | 0.744 | 0.707 | 0.583 | 13.2 |
| YOLO26-m | 0.588 | 0.529 | 0.424 | 0.752 | 0.720 | 0.564 | 35.4 |
| YOLO26-L | 0.608 | 0.553 | 0.442 | 0.752 | 0.736 | 0.596 | 44.4 |
| YOLO26-L + DINOv3 | 0.637 | 0.560 | 0.444 | 0.750 | 0.713 | 0.595 | 45.2 |
| YOLO26-L + DINOv3-ConvNeXt | 0.758 | 0.697 | 0.561 | 0.797 | 0.775 | **0.730** | 30.5 |
| **YOLO26-S + DINOv3-ConvNeXt** | **0.767** | **0.700** | **0.562** | **0.805** | **0.876** | 0.710 | 26.7 |

AP70-agn (class-agnostic AP@0.7) follows the official DETRAC protocol, so use it when comparing with published results.

### Detection vs. classification

| Model | AP50-95 (agnostic) | mAP50-95 (class-aware) | Gap (pts) |
|---|---:|---:|---:|
| YOLO26-n | 0.588 | 0.409 | 17.9 |
| YOLO26-s | 0.592 | 0.429 | 16.3 |
| YOLO26-m | 0.601 | 0.424 | 17.6 |
| YOLO26-L | 0.598 | 0.442 | 15.6 |
| YOLO26-L + DINOv3 | 0.595 | 0.444 | 15.1 |
| YOLO26-L + DINOv3-ConvNeXt | 0.642 | 0.561 | **8.1** |
| YOLO26-S + DINOv3-ConvNeXt | **0.645** | **0.562** | 8.3 |

"Agnostic" counts every box as just "vehicle". The gap is how much accuracy the model loses by assigning the wrong vehicle class.

### mAP50-95 by weather

| Model | Sunny | Cloudy | Rainy | Night | Sunny − worst (pts) |
|---|---:|---:|---:|---:|---:|
| YOLO26-n | 0.588 | 0.470 | 0.367 | 0.339 | 24.9 |
| YOLO26-s | 0.633 | 0.459 | 0.386 | 0.372 | 26.1 |
| YOLO26-m | 0.628 | 0.494 | 0.366 | 0.382 | 26.2 |
| YOLO26-L | 0.629 | 0.524 | 0.411 | 0.329 | 30.0 |
| YOLO26-L + DINOv3 | 0.607 | 0.499 | 0.381 | 0.474 | 22.6 |
| YOLO26-L + DINOv3-ConvNeXt | 0.667 | **0.564** | **0.547** | 0.545 | **12.2** |
| YOLO26-S + DINOv3-ConvNeXt | **0.678** | 0.540 | 0.536 | **0.554** | 14.2 |

### Caveats

- **One training run per model, with no repeated seeds.** Differences of 1–2 points (s vs. m, L vs. L + DINOv3, S-ConvNeXt vs. L-ConvNeXt) are within likely run-to-run noise. The ConvNeXt gain of about 12 points is far outside that range.
- **Inference time** is `evaluate.py`'s `ms/img`, which measures model forward time only, at the eval batch size. Compare models on speed only if they were timed on the same GPU, with the same precision, batch size and image size. For deployment latency (preprocessing, NMS, TensorRT/ONNX), use part 4.
- **YOLO26-s timing:** the overall figure (13.2 ms) doesn't match its per-weather times (14.5–14.6 ms). Re-time it before relying on that number.
- Precision and recall are measured at a single operating point (the Ultralytics default). mAP doesn't depend on a threshold and is the main metric.

### Next steps

- **Benchmark all seven models in one part 4 run** (same machine, TensorRT FP16) to confirm the speed ranking.
- **Try a smaller ConvNeXt backbone.** The S and L detectors score the same, so most of the remaining latency is in the backbone.
- **Distillation:** distilling L-ConvNeXt into S-ConvNeXt is unlikely to help, since they already score the same. The interesting experiment is distilling a ConvNeXt teacher into the stock `yolo26s` (13 ms), if the teacher meets the requirements in [part 5](#knowledge-distillation-part-5).

## Setup

```bash
pip install ultralytics opencv-python pyyaml
# GPU: install the CUDA build of PyTorch first — https://pytorch.org/get-started/locally/
# Part 4 only: export backends (onnx, openvino, tensorrt, …) are installed by Ultralytics on first use.
#   If auto-install is blocked, install them yourself, e.g. pip install onnx onnxruntime-gpu openvino nncf
```

## Run

```bash
# 1. Data (~10–20 min; ~2.5 GB at stride 5)
python prepare_data.py --root D:\vehicle_tracking\dataset --out D:\vehicle_tracking\yolo_detrac

# 2. Train
python train.py --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --model yolo26s.pt --epochs 50

# 3. Evaluate
python evaluate.py --weights runs\detrac\baseline\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --out eval\yolo26s_baseline

# 4. Benchmark inference speed (run once per machine, then merge)
python benchmark.py --weights runs\detrac\baseline\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --formats torch,onnx,engine --precisions fp32,fp16 --devices 0,cpu --tag rtx-box
python benchmark.py --compare bench\*\benchmark.json --out bench

# 5. Distillation: train a teacher with part 2 (e.g. --model yolo26m.pt), then the student with it
python distill.py --teacher runs\detrac\<teacher run>\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --name s_distilled
python evaluate.py --weights runs\detrac\s_distilled\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --out eval\yolo26s_distilled
```

## Evaluation output (part 3)

Console table, plus `metrics.json`, `summary.csv`, plots and annotated samples in `--out`:

```
=== UA-DETRAC test — best.pt ===
subset           P       R   mAP50   mAP70  mAP50-95  AP70-agn  ms/img
all          0.812   0.703   0.742   0.611     0.528     0.664     6.4
cloudy       ...
night        ...
rainy        ...
sunny        ...
```

- **mAP70**: mean over the 4 classes at IoU 0.7.
- **AP70-agn** (class-agnostic AP@0.7): all vehicles treated as one class, with agnostic NMS. This is how the official DETRAC benchmark scores detection, so **use this number to compare with published results**. A large gap between `AP70-agn` and `mAP70` means the model finds vehicles but confuses their classes.
- The agnostic pass validates every subset a second time (roughly doubles eval time). Skip it with `--no-agnostic`.
- `ms/img` is model forward time only at the eval batch size. For deployment latency use part 4.

## Inference benchmark (part 4)

For every device × format × precision it exports the model (cached in `bench/<tag>/exports/`), times end-to-end `predict()` calls (preprocess + inference + NMS) on preloaded frames after warm-up, and reports cold start, median / p90 / p99 latency, images/s, model size, and speed-up vs PyTorch FP32 on the same device. Results go to `bench/<tag>/benchmark.json` and `benchmark.csv`, saved after each combination.

```bash
# Intel CPU: OpenVINO incl. INT8, pinned to 4 threads
python benchmark.py --weights best.pt --formats torch,onnx,openvino --precisions fp32,fp16,int8 --devices cpu --threads 4 --tag laptop

# Edge device without the dataset (e.g. Jetson): time on any folder of frames
python benchmark.py --weights best.pt --images frames\ --formats engine --precisions fp16 --devices 0 --tag jetson

# Speed + accuracy: also compute mAP on 500 test images for each combination
python benchmark.py --weights best.pt --val-images 500

# Merge all machines into one table (bench\compare.csv)
python benchmark.py --compare bench\*\benchmark.json --out bench
```

| Option | Meaning |
|---|---|
| `--formats` | `torch, torchscript, onnx, engine` (TensorRT), `openvino, coreml, tflite, ncnn` |
| `--precisions` | `fp32, fp16, int8` (INT8 calibrates on `--data`) |
| `--devices` | `0` (GPU), `cpu`, `mps` (Apple) — comma list |
| `--batch` | `1` = latency (default); `>1` = throughput |
| `--imgsz` | Default 960, same as training/eval |
| `--conf` | Default 0.25 — a realistic threshold; 0.001 would inflate NMS time |
| `--threads` | Pin CPU threads for comparable CPU numbers |
| `--val-images N` | Also report mAP50 / mAP70 per combination, to see what FP16 / INT8 costs in accuracy |
| `--tag` | Machine label (default: hostname) |

Notes:
- Impossible combinations (TensorRT on CPU, FP16 ONNX on CPU, CoreML off macOS, …) are skipped with a reason; a failing backend is logged and the run continues.
- TensorRT engines are tied to the GPU and TensorRT version that built them — don't copy `exports/` between machines.
- INT8 isn't automatically faster (ONNX Runtime INT8 on CPU is often slower than FP32). It usually pays off with TensorRT or OpenVINO — check speed **and** `--val-images` mAP before adopting it.
- For stable numbers: close other GPU jobs, plug laptops in, and on Jetson run `sudo nvpmodel -m 0 && sudo jetson_clocks` first.
- Works with both older (`half` / `int8`) and newer (`quantize`) Ultralytics export APIs.

## Choosing a model size

YOLO26 (COCO-pretrained). Params / FLOPs / mAP / T4 speed are from the Ultralytics docs (fused model, 640 px); file size and checkpoint params measured from the released `.pt` files.

| Model | `.pt` file | Params (fused) | FLOPs @640 | FLOPs @960 (est.) | COCO mAP50-95 | T4 TensorRT |
|---|---|---|---|---|---|---|
| yolo26n | 5.5 MB | 2.4 M | 5.5 B | ~12 B | 40.9 | 1.7 ms |
| yolo26s | 20.4 MB | 9.5 M | 20.9 B | ~47 B | 48.6 | 2.5 ms |
| yolo26m | 44.3 MB | 20.4 M | 68.4 B | ~154 B | 53.1 | 4.7 ms |
| yolo26l | 53.2 MB | 24.8 M | 86.8 B | ~195 B | 55.0 | 6.2 ms |
| yolo26x | 118.7 MB | 55.7 M | 194.4 B | ~437 B | 57.5 | 11.8 ms |

- Released checkpoints are FP16 and ~6% larger than the fused count (they keep the training-only one-to-many head). FP32 ONNX exports are ~2× the `.pt` size.
- Rough deployment guide: **n** for CPUs / small edge devices, **s** for Jetson Orin or a desktop GPU, **m** for server GPUs; drop back to n/s when one GPU serves many streams.
- For traffic cameras, resolution competes with model size: s at 960 px often beats m at 640 px, because distant vehicles are only a few pixels wide.
- Confirm on your own hardware with part 4.

## Knowledge distillation (part 5)

`distill.py` trains a smaller student with guidance from a frozen teacher, using Ultralytics' built-in distillation (`distill_model`). Ultralytics' recommended teacher for each student: n ← s, s ← m, m ← x, l ← x. The teacher must be trained on this same dataset (same 4 classes) first, with part 2.

```bash
# 1. Train the teacher (part 2)
python train.py --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --model yolo26m.pt --epochs 50

# 2. Check the pair works (1 epoch on 1% of the data; prints dis_loss)
python distill.py --teacher runs\detrac\<teacher run>\weights\best.pt --check

# 3. Distill into yolo26s, then score it with part 3
python distill.py --teacher runs\detrac\<teacher run>\weights\best.pt --name s_distilled
python evaluate.py --weights runs\detrac\s_distilled\weights\best.pt --out eval\yolo26s_distilled

# Other students / weights
python distill.py --teacher <yolo26s teacher>.pt --student yolo26n.pt --name n_from_s
python distill.py --teacher <teacher>.pt --dis 8 --name s_dis8      # stronger distillation
python distill.py --teacher <teacher>.pt --name s_distilled --resume  # continue an interrupted run
```

| Option | Meaning |
|---|---|
| `--teacher` | Teacher weights trained on UA-DETRAC (required) |
| `--student` | Student start weights; default `yolo26s.pt` (COCO-pretrained) |
| `--dis` | Distillation loss weight (default 6.0); raise it if `dis_loss` is tiny |
| `--batch` | Default 16; the teacher also uses GPU memory, so lower it (or use `-1`) if you run out |
| `--check` | Compatibility test only: 1 epoch on 1% of the data |
| `--resume` | Resume `runs/detrac/<name>/weights/last.pt`; the teacher is reloaded automatically |
| `--epochs`, `--imgsz`, `--device`, `--cache`, `--name` | Same as part 2 (defaults 50, 960, `0`, none, `s_distilled`) |

- Only the student is saved/exported, so there is no extra inference cost. A `dis_loss` column appears in the training log.
- Training is slower than part 2: the teacher runs a forward pass on every batch.
- Distillation matches the three neck feature maps feeding the Detect head. A 1×1-conv projector fixes channel differences, but the teacher must:
  1. be an Ultralytics `.pt` with a **YOLO26** Detect head (YOLOv8 / YOLO11 teachers aren't supported);
  2. output features at the **same strides (8 / 16 / 32)** as the student;
  3. be trained on **UA-DETRAC with the same classes**.
- **DINOv3-backbone teacher** (e.g. YOLO26-L with a DINOv3 ViT backbone): works only if it's built as an Ultralytics YOLO26 model meeting the rules above. DEIMv2 or other non-Ultralytics detectors need custom distillation code (e.g. pseudo-labels). Check that the teacher actually beats yolo26l/x on part 3 (agnostic AP70, especially night / rainy) before using it, and check the DINOv3 licence before commercial use. In the [results](#results), the DINOv3 ViT variant did **not** beat yolo26l (0.444 vs. 0.442 mAP50-95), while the DINOv3-ConvNeXt variants did by about 12 points. That makes a ConvNeXt model the teacher to try.
- Use `--check` on any new teacher first: if it trains and `dis_loss` is non-zero, the pair works.
- Suggested comparison, all evaluated with part 3 and kept in `eval/<name>/summary.csv`:

  | Run | Command |
  |---|---|
  | s baseline | part 2 with `--model yolo26s.pt` |
  | s ← m | `distill.py --teacher <m>.pt --name s_from_m` |
  | s ← l | `distill.py --teacher <l>.pt --name s_from_l` |
  | s ← DINOv3-L | `distill.py --teacher <dinov3>.pt --name s_from_dinov3` |
  | s ← DINOv3-ConvNeXt | `distill.py --teacher <dinov3-convnext>.pt --name s_from_convnext` |

  Then tune `--dis` on the best pair, and check the winner's speed is unchanged with part 4.

## Deploy on Google Cloud

Train and distill on a Vertex AI GPU, keep every run in the Model Registry, and serve the student as an autoscaling HTTP API on Cloud Run.

```
laptop ──gcloud builds──▶ Artifact Registry (detrac-train, detrac-serve images)
   │
   ├─ submit_job.py ──▶ Vertex AI custom job (g2-standard-8 + L4, optional Spot)
   │                      train_entry.py: data from GCS → train / distill → evaluate → export ONNX
   │                      └─▶ gs://BUCKET/runs/<name>/{model, artifacts, checkpoints}
   ├─ register_model.py ─▶ Vertex AI Model Registry (one model, a version per run, test metrics attached)
   └─ gcloud run deploy ─▶ Cloud Run: FastAPI + ONNX Runtime on CPU, scales to zero
                              ▲
                     client.py (latency test, annotated output)
```

| File | Runs on | What it does |
|---|---|---|
| `gcp/Dockerfile.train`, `gcp/cloudbuild-train.yaml` | Cloud Build | Training image: Ultralytics CUDA base + parts 2–5 + `train_entry.py` |
| `gcp/train_entry.py` | Vertex AI | Job entrypoint: downloads data, trains (`train.py`) or distills (`distill.py`), evaluates (`evaluate.py`), exports NMS-free ONNX, optional GPU benchmark (`benchmark.py --benchmark`), uploads results. Spot-safe: syncs `last.pt` and resumes after preemption |
| `gcp/submit_job.py` | laptop | Submits a job (machine, GPU, Spot, run name, passthrough args) |
| `gcp/register_model.py` | laptop | Adds a run's `model/` folder as a Model Registry version, with mAP / AP70-agnostic in the description and labels |
| `gcp/serve/` | Cloud Run | Inference API (`app.py`, `Dockerfile`): ONNX Runtime CPU, Vertex-compatible `/predict`, `/detect` upload, `/health` |
| `gcp/client.py` | laptop | Calls the service: annotated image, latency test (round trip vs server time) |
| `gcp/deploy_endpoint.py` | laptop | Alternative to Cloud Run: deploys a registry version to a Vertex AI endpoint (canary traffic split, predict test, undeploy) |

### One-time setup

Needs the [gcloud CLI](https://cloud.google.com/sdk/docs/install) and a project with billing. Commands work in PowerShell, cmd or bash; replace `PROJECT` and `BUCKET`.

```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project PROJECT
gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com run.googleapis.com storage.googleapis.com
gcloud storage buckets create gs://BUCKET --location=us-central1
gcloud artifacts repositories create detrac --repository-format=docker --location=us-central1
pip install google-cloud-aiplatform google-cloud-storage requests
```

GPU quota: new projects often have 0 L4s for Vertex AI training. Check **IAM & Admin → Quotas** for Vertex AI custom-training NVIDIA L4 GPUs in `us-central1` (Spot uses a separate preemptible quota) and request 1 if needed — approval can take a while, so do this first.

### 1. Upload the dataset (output of part 1)

```bash
tar -cf yolo_detrac.tar -C D:\vehicle_tracking yolo_detrac
gcloud storage cp yolo_detrac.tar gs://BUCKET/data/yolo_detrac.tar
```

`tar` is built into Windows 10+. The job rewrites the Windows `path:` in `dataset.yaml` automatically.

### 2. Build the training image (in the cloud — no local Docker needed)

Run from the project folder (`.gcloudignore` keeps data, runs and weights out of the upload):

```bash
gcloud builds submit --config gcp/cloudbuild-train.yaml --substitutions=_IMAGE=us-central1-docker.pkg.dev/PROJECT/detrac/detrac-train:v1
```

### 3. Train and distill on Vertex AI

```bash
# baseline student and teacher
python gcp/submit_job.py --project PROJECT --bucket gs://BUCKET --image us-central1-docker.pkg.dev/PROJECT/detrac/detrac-train:v1 --data-uri gs://BUCKET/data/yolo_detrac.tar --name yolo26s-baseline --scale s --spot
python gcp/submit_job.py --project PROJECT --bucket gs://BUCKET --image us-central1-docker.pkg.dev/PROJECT/detrac/detrac-train:v1 --data-uri gs://BUCKET/data/yolo_detrac.tar --name yolo26m-teacher --scale m --spot

# distilled student (after the teacher finishes); --benchmark adds PyTorch/ONNX/TensorRT timings on the L4
python gcp/submit_job.py --project PROJECT --bucket gs://BUCKET --image us-central1-docker.pkg.dev/PROJECT/detrac/detrac-train:v1 --data-uri gs://BUCKET/data/yolo_detrac.tar --name s-from-m --mode distill --model yolo26s.pt --teacher-uri gs://BUCKET/runs/yolo26m-teacher/model/best.pt --spot --benchmark

# follow a job
gcloud ai custom-jobs stream-logs JOB_ID --region=us-central1
```

| Option | Meaning |
|---|---|
| `--name` | Run name; outputs go to `gs://BUCKET/runs/<name>/` |
| `--mode` | `train` (part 2) or `distill` (part 5, needs `--teacher-uri`) |
| `--scale`, `--backbone` | Train mode: passed to `train.py` (`--backbone dinov3` with `--epochs1` / `--epochs2` for the two-stage recipe) |
| `--model` | Distill mode: student weights, e.g. `yolo26s.pt` |
| `--env KEY=VALUE` | Environment variable for the job, e.g. `HF_TOKEN=...` if the DINOv3 weights need a Hugging Face login |
| `--spot` | Spot VM: large discount, can be preempted; the job restarts, restores the synced run folders and re-runs the same command with `--resume` (so `train.py` continues the right DINOv3 stage); a finished run is never retrained |
| `--machine-type` | Default `g2-standard-8` (8 vCPU, 32 GB, 1× L4) |
| `--benchmark` | Also run part 4 on the job's GPU (TensorRT FP16 etc.) |
| `--wait` | Block until the job finishes |
| `-- …` | Anything after `--` goes to `train.py` / `distill.py`, e.g. `-- --cache ram` |

Each run writes:

```
gs://BUCKET/runs/<name>/
  model/        model.onnx (NMS-free, for serving), best.pt, metrics.json, summary.csv, run_info.json
  artifacts/    train/ (results.csv, plots, weights), eval/ (plots, samples), bench/ (if --benchmark)
  checkpoints/  last.pt during training, best.pt + DONE when finished
```

`run_info.json` records the model, teacher, epochs, GPU, image, training time and the test metrics.

### 4. Register in the Model Registry

```bash
# build the serving image first (step 5) — the registry stores which container serves the model
python gcp/register_model.py --project PROJECT --artifact-uri gs://BUCKET/runs/yolo26s-baseline/model --serving-image us-central1-docker.pkg.dev/PROJECT/detrac/detrac-serve:v1
python gcp/register_model.py --project PROJECT --artifact-uri gs://BUCKET/runs/s-from-m/model --serving-image us-central1-docker.pkg.dev/PROJECT/detrac/detrac-serve:v1 --alias candidate
```

All runs become versions of one model (`ua-detrac-detector`); each version's description shows its mAP50 / mAP70 / AP70-agnostic, so you can compare them in the console. Use `--alias production` on the version you deploy.

### 5. Serve on Cloud Run

```bash
# bake the chosen model into the image (fast cold starts, version pinned to the image tag)
gcloud storage cp gs://BUCKET/runs/s-from-m/model/model.onnx gcp/serve/model/model.onnx
gcloud builds submit gcp/serve --tag us-central1-docker.pkg.dev/PROJECT/detrac/detrac-serve:v1

gcloud run deploy detrac-detector --image us-central1-docker.pkg.dev/PROJECT/detrac/detrac-serve:v1 --region us-central1 --cpu 2 --memory 2Gi --concurrency 2 --min-instances 0 --max-instances 3 --cpu-boost --allow-unauthenticated
```

- **Endpoints:** `GET /health`; `POST /detect` (multipart upload, `?conf=0.25`, `?annotate=true` returns a JPEG); `POST /predict` (Vertex AI format `{"instances": [{"b64": "..."}]}`). Responses include boxes in original-image pixels, class names, scores and server-side preprocess / inference / postprocess times.
- **Sizing:** ONNX Runtime uses every vCPU for one request, so keep `--concurrency` low (1–4) and scale with instances. More vCPUs (`--cpu 4`) cut latency per request.
- **Private service:** deploy with `--no-allow-unauthenticated` and call it with `client.py --auth`.
- **Without rebuilding:** leave `gcp/serve/model/` empty and add `--set-env-vars MODEL_URI=gs://BUCKET/runs/<name>/model/` (the service account needs read access to the bucket). Slower cold start.
- The same image also serves on a Vertex AI endpoint — see [step 7](#7-alternative-serve-on-a-vertex-ai-endpoint). An endpoint keeps at least one node running and billing; Cloud Run scales to zero when idle.

### 6. Test it and measure latency

```bash
python gcp/client.py --url https://detrac-detector-XXXX.run.app --image frame.jpg --annotate annotated.jpg
python gcp/client.py --url https://detrac-detector-XXXX.run.app --image D:\vehicle_tracking\yolo_detrac\images\test --n 200 --concurrency 4
```

It reports round-trip latency (median / p90 / p99), server-side model time, the network + queueing overhead and requests per second, and saves `client_results.json`. Put these numbers in your results table next to the part 4 benchmarks.

### 7. Alternative: serve on a Vertex AI endpoint

`gcp/deploy_endpoint.py` deploys a registered model version (step 4) to a Vertex AI endpoint, using the same serving image. Vertex AI copies the version's `model/` folder into the container and routes requests to `/predict`.

```bash
# deploy the model's default version (or pick one with --alias production / --version 3)
python gcp/deploy_endpoint.py deploy --project PROJECT --machine-type n1-standard-4

# send a test image: prints detections, round-trip and server-side latency
python gcp/deploy_endpoint.py predict --project PROJECT --image frame.jpg --annotate annotated.jpg --n 10

# canary: route 10% of traffic to the candidate version, 90% stays on the current one
python gcp/deploy_endpoint.py deploy --project PROJECT --alias candidate --traffic 10

python gcp/deploy_endpoint.py list --project PROJECT
python gcp/deploy_endpoint.py undeploy --project PROJECT            # stop node billing
python gcp/deploy_endpoint.py undeploy --project PROJECT --delete   # also delete the endpoint
```

| Option (`deploy`) | Meaning |
|---|---|
| `--machine-type` | Default `n1-standard-4` (4 vCPU). The image runs ONNX Runtime on CPU, so add vCPUs rather than a GPU |
| `--min-replicas` / `--max-replicas` | Nodes kept running / autoscaling ceiling (default 1–2) |
| `--target-cpu` | Scale out above this CPU % (default 60) |
| `--alias`, `--version` | Which registry version to deploy (default: the model's default version) |
| `--traffic` | Share of traffic for this version when the endpoint already serves another |
| `--spot` | Spot nodes: cheaper, can be preempted |

- Deployment takes roughly 10–20 minutes.
- Requests to a shared public endpoint must be 1.5 MB or smaller. `predict` re-encodes or shrinks an image only if it's over that; UA-DETRAC frames are far below it.
- Other ways to call it: `gcloud ai endpoints predict ENDPOINT_ID --region=us-central1 --json-request=request.json` with `{"instances": [{"b64": "..."}], "parameters": {"conf": 0.25}}`, or `aiplatform.Endpoint(...).predict(...)` from Python.
- **Cloud Run or Vertex AI endpoint?** Cloud Run is cheaper for a demo (scales to zero) and gives a plain HTTPS URL. A Vertex endpoint adds traffic splitting between versions, registry integration and Vertex monitoring, but bills for its nodes all the time it's deployed. Undeploy when you're not using it.

### Using a model trained on your own GPU

Train and evaluate locally (parts 2–5), then put the model where the registry expects it:

```bash
# NMS-free ONNX export at the training size
python -c "from ultralytics import YOLO; YOLO(r'runs\detrac\s_distilled\weights\best.pt').export(format='onnx', imgsz=960, nms=False)"

gcloud storage cp runs\detrac\s_distilled\weights\best.onnx gs://BUCKET/runs/s-distilled-local/model/model.onnx
gcloud storage cp runs\detrac\s_distilled\weights\best.pt eval\yolo26s_distilled\metrics.json eval\yolo26s_distilled\summary.csv gs://BUCKET/runs/s-distilled-local/model/

python gcp/register_model.py --project PROJECT --artifact-uri gs://BUCKET/runs/s-distilled-local/model --serving-image us-central1-docker.pkg.dev/PROJECT/detrac/detrac-serve:v1
```

Then deploy it with step 5 (Cloud Run) or step 7 (endpoint). A locally trained teacher can also be uploaded and used as `--teacher-uri` for a cloud distillation job.

### Cost control

- Use `--spot` for training; check current prices for L4 / G2 on the Vertex AI pricing page.
- Cloud Run with `--min-instances 0` costs nothing when idle; `--max-instances` caps the worst case.
- Don't leave Vertex AI endpoints deployed when you're not using them; set a budget alert under **Billing → Budgets & alerts**.
- Clean up: `gcloud run services delete detrac-detector --region us-central1`; delete old images in Artifact Registry and old runs in the bucket.

## Useful knobs

- `--train-stride / --test-stride` (part 1): keep every Nth frame. 5 is a good trade-off; 1 uses all ~83k train frames.
- `--single-class` (part 1): one `vehicle` class instead of car/bus/van/others.
- `--model` (part 2): `yolo26n.pt` (fastest) … `yolo26x.pt` (most accurate). Any Ultralytics detection weights work.
- `--batch -1` (part 2): auto-size the batch to your GPU memory.
- `--cache ram` (part 2): much faster epochs if you have ~16 GB spare RAM.
- `--device cpu` (parts 2–3): works, but full training is impractical without a GPU.
- `--no-agnostic` (part 3): skip the class-agnostic pass for a faster eval.
- `--no-weather` (part 3): skip the per-weather breakdown.
- `--reexport` (part 4): ignore cached exports, e.g. after retraining with the same output path.
- `--dis` (part 5): distillation strength; try 4–10 around the default 6.0.
- `--check` (part 5): test a teacher/student pair before a full run.

## Notes

- Val sequences come from the official **train** set; the official **test** set is only touched in part 3.
- Ignored regions are blacked out in test images as well, approximating the official DETRAC rule that detections inside them don't count.
- Keep each run's `eval/<name>/summary.csv` — it's the comparison table for later experiments (distillation, bigger models, tracking). Likewise keep `bench/<tag>/benchmark.json` for speed comparisons.
- When comparing to published DETRAC results, use `AP70_agnostic` from part 3.
- Cloud runs keep the same comparison data in `gs://BUCKET/runs/<name>/model/` (`summary.csv`, `run_info.json`) and in the Model Registry version descriptions.
