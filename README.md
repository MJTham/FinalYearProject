# YOLOv8 Continual Learning (Experience Replay)

**Preventing Catastrophic Forgetting in Object Detection using Experience Replay and iCaRL Herding.**

## Quick Start

### 1. Install (Python 3.10+)
```bash
git clone https://github.com/MJTham/FinalYearProject.git
cd FinalYearProject
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
```
*(For NVIDIA CUDA GPUs, install the matching CUDA PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before installing the remaining packages.)*

### 2. Device Selection & Reproducibility
All pipeline scripts automatically select the best available device in order **`cuda` → `mps` → `cpu`**. You can override the device or random seed via CLI flags or environment variables:
```bash
DEVICE=cpu python src/02_train_baseline.py --epochs 5 --seed 42
```

### 3. Run the Pipeline
Place your PASCAL VOC dataset under `data/VOC/{train,valid}/{images,labels}` (or pass `--data-dir`), then run the scripts in order:
```bash
python src/01_prepare_data.py      # Split PASCAL VOC into Task 1 (0-9) & Task 2 (10-19)
python src/02_train_baseline.py    # Train Task 1 Baseline
python src/03_train_naive.py       # Train Task 2 Naively (Catastrophic Forgetting)
python src/04_herding.py           # Build Exemplar Memory (iCaRL Herding + FAISS)
python src/05_train_continual.py   # Train Task 2 + Task 1 Exemplars (Merged Labels)
python src/06_evaluate.py          # Evaluate & Write evaluation_results/metrics.json
```

### 4. Launch Dashboard
```bash
streamlit run app.py --server.address 127.0.0.1
```

### 5. Run Tests & Compile Check
```bash
pip install -r requirements-dev.txt
python -m compileall -q app.py src tests
pytest -v
```

---

## Security & Artifact Integrity
Committed model checkpoints (`models/*.pt`) and the exemplar index (`data/memory.index`) are verified against SHA-256 digests in `models/checksums.json` before deserialization. Pass `--skip-checksum` on CLI scripts only when intentionally loading freshly retrained local weights.

---

## Project Structure
```text
src/
├── config.py                 # Centralized paths, device resolution, seeding, SHA-256 checks
├── 01_prepare_data.py        # Data Split & Leakage Validation
├── 02_train_baseline.py      # Phase 1 Training (Task 1)
├── 03_train_naive.py         # Phase 2 Training (Naive Task 2)
├── 04_herding.py             # Memory Selection (iCaRL Herding)
├── 05_train_continual.py     # Phase 3 Training (Continual Experience Replay)
├── 06_evaluate.py            # Evaluation & Atomic Metrics Reporting
└── utils/                    # FeatureExtractor, FaissManager, Replay Dataloader
tests/                        # CPU unit tests for backend, ML, and dashboard helpers
```

## Results
The **Continual Model** retains Task 1 knowledge (reducing mAP@50 forgetting from **51.92%** to **14.72%**) while achieving **70.98%** mAP@50 on Task 2. See `evaluation_results/metrics.json` for full metrics.
