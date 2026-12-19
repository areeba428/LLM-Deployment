# LLM-Deployment: Saffron Table RAG Assistant

An end-to-end LLM containerization and MLOps project: a retrieval-augmented
assistant for a fictional restaurant, **Saffron Table**. It answers customer
questions about the menu, prices, ingredients, allergens, opening hours, delivery
and refunds **only** from a 5-page menu PDF, cites the PDF page numbers, and
politely refuses anything the PDF does not cover (for example, "Do you serve sushi?").

Everything runs on a CPU-only laptop (no GPU) inside WSL2. LoRA fine-tuning is the
one GPU step and runs on Google Colab.

> The restaurant, its address, phone numbers and staff are fictional. The name is
> configured in one place: `RESTAURANT_NAME`.

## Architecture

```
                         TRAINING (Colab GPU)                        SERVING (local CPU)
 data/menu_facts.json ─► Training dataset ─► LoRA fine-tuning ─► MLflow Tracking
                                                                       │
                                                                       ▼
                                                            MLflow Model Registry
                                                  (qwen-restaurant-assistant@production)
                                                                       │
                                                                       ▼
 User ─► Streamlit GUI ─► Sentence Transformer ─► ChromaDB    MLflow Model Serving
              │            (all-MiniLM-L6-v2)     (top-k chunks)  (Qwen2.5-1.5B + LoRA)
              │                                        │               ▲
              │   best similarity < threshold? ─► Refusal (no LLM call)│
              │                                        │               │
              └──── prompt(context + question) ────────┴─► FastAPI metrics wrapper
                                                                       │
                                     Answer + PDF page citations ◄─────┘

 Monitoring: Prometheus scrapes the Streamlit app and the model wrapper; Grafana shows dashboards.
 Delivery:   Jenkins builds images, runs pytest, pushes to Docker Hub, deploys to Minikube.
```

| Component | Technology |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct (CPU inference) + LoRA adapter, merged at load time |
| Fine-tuning | PEFT LoRA on Google Colab, logged to MLflow |
| Registry / serving | MLflow Model Registry + MLflow Model Serving, behind a FastAPI wrapper exposing `/metrics` |
| Retrieval | sentence-transformers `all-MiniLM-L6-v2` + ChromaDB |
| UI | Streamlit |
| Containers | Docker (shared slim base image, multi-stage builds, CPU-only PyTorch), Docker Compose |
| CI/CD | Jenkins (runs as a container) |
| Orchestration | Kubernetes on Minikube (profile `llm`) |
| Monitoring | Prometheus + Grafana |

## Repository layout

| Path | Contents |
|---|---|
| `app/` | Streamlit GUI, PDF ingestion, retrieval, generation client, Prometheus metrics |
| `mlflow/` | Dataset builder, model logging/registration, serving wrapper |
| `notebooks/` | Colab notebook for LoRA fine-tuning |
| `docker/` | Dockerfiles and `docker-compose.yml` |
| `jenkins/` | Jenkinsfile and Jenkins container setup |
| `k8s/` | Kubernetes manifests for Minikube |
| `monitoring/` | Prometheus config, Grafana datasource and dashboard |
| `data/` | Menu PDF and `menu_facts.json` (generated) |
| `tests/` | pytest suite |
| `scripts/` | Setup, PDF generation and verification, disk checks, cleanup |

## Status

- [x] Phase 0: environment setup (Docker Engine in WSL, kubectl, Minikube)
- [x] Phase 1: menu PDF + facts JSON
- [x] Task 1: repository setup
- [x] Task 2: application (Streamlit, ingestion, retrieval + refusal gate, metrics, tests)
- [ ] Task 3: MLflow (dataset, LoRA, registry, serving)
- [ ] Task 4: Docker / Compose
- [ ] Task 5: Jenkins
- [ ] Task 6: Kubernetes (Minikube)
- [ ] Task 7: Monitoring

## Setup

### Prerequisites

- Windows with WSL2 and a dedicated Ubuntu 24.04 distro (`llm`), with `systemd=true` in `/etc/wsl.conf`
- About 30 GB free on the drive that holds the distro
- Work inside the Linux filesystem (`~/LLM-Deployment`), not under `/mnt/c` or `/mnt/d`, because those are slow

### 1. Install tools (once)

```bash
sudo bash scripts/setup_env.sh   # Docker Engine, kubectl, Minikube, python3-venv; skips what is installed
```

Then restart the distro so the `docker` group applies. Close VS Code and, in Windows PowerShell, run:

```powershell
wsl --terminate llm
```

Verify:

```bash
docker run --rm hello-world && minikube version && kubectl version --client && bash scripts/check_disk.sh
```

### 2. Generate the menu PDF

```bash
python3 -m venv .venv
.venv/bin/pip install --no-cache-dir -r requirements-dev.txt
.venv/bin/python scripts/generate_menu_pdf.py     # writes data/saffron_table_menu.pdf + data/menu_facts.json
.venv/bin/python scripts/verify_menu_pdf.py       # 5 pages, clean text, no sushi/pizza/alcohol
```

### 3. Configuration

```bash
cp .env.example .env    # then edit; .env is git-ignored
```

### 4. Run the app locally (development, without Docker Compose)

```bash
# App dependencies: CPU-only torch first, from the PyTorch CPU index (avoids multi-GB CUDA wheels)
.venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
.venv/bin/pip install --no-cache-dir -r app/requirements.txt -r requirements-dev.txt

# ChromaDB server (throwaway dev container; Compose/K8s use persistent volumes)
docker run -d --rm --name llm-chroma-dev -m 512m -p 8000:8000 chromadb/chroma:1.5.9

# Index the PDF (parse -> chunk with page numbers -> embed -> ChromaDB)
CHROMA_HOST=localhost .venv/bin/python -m app.ingest          # add --dry-run to just print the chunks

# GUI on http://localhost:8501 (open it in your Windows browser; WSL forwards localhost)
CHROMA_HOST=localhost .venv/bin/streamlit run app/streamlit_app.py
# Prometheus metrics: http://localhost:9100/metrics (available after the first page load)
```

Until model serving exists (Task 3), answers show "model unavailable" plus the retrieved passages;
refusals of out-of-scope questions already work, because they never call the model.

**Tests**

```bash
.venv/bin/pytest -m "not model"     # fast unit tests, no downloads
.venv/bin/pytest                    # also the in-scope/out-of-scope tests with the real embedding model
.venv/bin/python scripts/calibrate_threshold.py    # similarity scores for picking SIMILARITY_THRESHOLD
```

**How refusal works.** Two layers:
1. *Retrieval gate (no LLM call):* refuse when the best chunk's cosine similarity is below
   `SIMILARITY_THRESHOLD` (0.35). Calibration: in-scope questions score about 0.46-0.75 and
   out-of-domain ones 0.07-0.25. Between `KEYWORD_FLOOR` (0.15) and the threshold, a distinctive
   question word found verbatim in a retrieved chunk still reaches the LLM. This rescues names the
   embedding model doesn't know, e.g. "Do you accept JazzCash?" scores 0.23.
2. *Grounded prompt:* on-topic questions about things not on the menu ("Do you serve sushi?" scores
   0.385) pass the gate, so the model is instructed, and fine-tuned in Task 3, to reply with the
   exact refusal sentence when the context lacks the answer.

### 5. Run locally with Docker Compose

_Added in Task 4._

### 6. Deploy to Minikube

_Added in Task 6._

### 7. Monitoring

_Added in Task 7._

## Disk-space tips

The whole project is budgeted at about 30 GB.

- `scripts/check_disk.sh` reports the **real** free space. Inside WSL, `df -h /` shows the
  virtual disk's maximum size (about 1 TB), not what is free on the Windows drive.
- `scripts/cleanup.sh` prunes Docker build cache and dangling images; `--minikube` also
  prunes inside the Minikube node. Run it after image rebuilds or Jenkins runs. It never prunes
  containers, because that would delete a stopped Minikube cluster.
- Only CPU-only PyTorch is installed (`--index-url https://download.pytorch.org/whl/cpu`). CUDA
  wheels would add several GB.
- Only the base model and the small LoRA adapter are stored; they are merged at load time. The
  base model is downloaded once into a shared Hugging Face cache volume.
- Give back freed space to Windows: `wsl --manage llm --set-sparse true` (PowerShell, distro
  stopped), then occasionally `sudo fstrim -av` inside WSL.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `permission denied ... /var/run/docker.sock` | Your session predates being added to the `docker` group. Run `wsl --terminate llm` in PowerShell and reopen. Opening a new terminal tab is not enough. |
| Docker daemon not running in WSL | Check that `/etc/wsl.conf` has `[boot] systemd=true`, then `sudo systemctl enable --now docker`. |
| GitHub download returns 403 | Use the apt, PyPI, Docker Hub or Hugging Face equivalent; the setup script avoids GitHub. |
| `pip install` extremely slow | PyPI's CDN can be very slow on this network (measured 0.06-0.13 MB/s, while Hugging Face gave 1.6 MB/s). Let it run, use `--no-cache-dir`, and rely on Docker layer caching so packages are downloaded once. |
| "You are sending unauthenticated requests to the HF Hub" | Harmless warning. Optionally set `HF_TOKEN` in `.env` for higher rate limits. Set `HF_HUB_OFFLINE=1` once models are cached. |
| Streamlit sidebar: "Model serving" red | Expected until Task 3 serving is running; check `MLFLOW_SERVING_URL`. |
| Every question is refused | Has the PDF been indexed (`python -m app.ingest`)? Check the chunk count in the sidebar and `SIMILARITY_THRESHOLD`. |
| Menu PDF has 6 pages | Content overflowed a page (page 4 is nearly full). Shorten text or adjust styles in `scripts/generate_menu_pdf.py`, then rerun the verifier. |

_More entries (memory limits, slow CPU inference, loading images into Minikube) are added with the tasks they relate to._
