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
| `app/` | Streamlit GUI (`run.py` entry point), PDF ingestion, retrieval, generation client, Prometheus metrics |
| `mlflow/` | Dataset builder, int8 pyfunc model, registration, serving wrapper; `adapter/` (gitignored) holds the LoRA adapter |
| `notebooks/` | Colab notebook for LoRA fine-tuning |
| `docker/` | Dockerfiles and `docker-compose.yml` |
| `Jenkinsfile`, `jenkins/` | Pipeline, and the Jenkins container (image, pinned plugins, configuration as code) |
| `k8s/` | Kubernetes manifests for Minikube (kustomize) |
| `k8s/monitoring/` | Prometheus config, Grafana provisioning and dashboard JSON |
| `data/` | Menu PDF and `menu_facts.json` (generated) |
| `tests/` | pytest suite (44 tests) |
| `docs/PROJECT_SUMMARY.md` | One-page project summary: results, decisions, limits |
| `scripts/` | Setup, PDF generation/verification, image build, deploy (app + monitoring), disk checks, cleanup |

## Status

- [x] Phase 0: environment setup (Docker Engine in WSL, kubectl, Minikube)
- [x] Phase 1: menu PDF + facts JSON
- [x] Task 1: repository setup
- [x] Task 2: application (Streamlit, ingestion, retrieval + refusal gate, metrics, tests)
- [x] Task 3: MLflow (dataset, Colab LoRA, tracking, registry, int8 CPU serving, metrics wrapper)
- [x] Task 4: Docker / Compose
- [x] Task 5: Jenkins
- [x] Task 6: Kubernetes (Minikube)
- [x] Task 7: Monitoring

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
2. *Grounded prompt + LoRA:* on-topic questions about things not on the menu ("Do you have pasta?" scores 0.353)
   pass the gate, so the model is instructed, and fine-tuned, to reply with the exact refusal sentence.
3. *Grounding check:* if the model still claims "we do not serve/have X" and X appears nowhere in the retrieved
   passages, the claim isn't supported by the PDF (even if the model adds a page citation), so the app replaces it
   with the refusal (`rag_refusals_total{reason="ungrounded"}`). Live example: "Do you serve sushi?"

| Question | Refused by |
|---|---|
| "What is the capital of France?", "Can I order a pepperoni pizza?" | 1. similarity gate (no LLM call) |
| "Do you have pasta?" | 2. LoRA model's refusal sentence |
| "Do you serve sushi?" | 3. grounding check ("No, we do not serve sushi (Page 3)" was not supported) |

### 5. Fine-tune, register and serve the model (MLflow)

```
mlflow/build_dataset.py ─► mlflow/data/{train,eval}.jsonl ─► notebooks/lora_finetune_colab.ipynb (Colab L4)
        ─► saffron_lora_adapter.zip ─► mlflow/adapter/ ─► register_model.py ─► MLflow Registry
        (qwen-restaurant-assistant@production) ─► mlflow models serve :5001 ─► FastAPI wrapper :8080 ─► app
```

```bash
.venv/bin/pip install --no-cache-dir -r mlflow/requirements.txt -r mlflow/wrapper/requirements.txt

# 1. Dataset (80 train / 26 eval, ~20% refusals; same prompts and retrieved context as serving)
.venv/bin/python mlflow/build_dataset.py

# 2. Colab (L4): open notebooks/lora_finetune_colab.ipynb, upload ONLY these two files into /content:
#      mlflow/data/train.jsonl -> /content/train.jsonl
#      mlflow/data/eval.jsonl  -> /content/eval.jsonl
#    (the first cell stops with a clear error if either is missing), then Run all; it downloads saffron_lora_adapter.zip
mkdir -p /mnt/c/Users/areeb/Downloads/colab_upload && cp mlflow/data/{train,eval}.jsonl notebooks/lora_finetune_colab.ipynb /mnt/c/Users/areeb/Downloads/colab_upload/
python3 -m zipfile -e /mnt/c/Users/areeb/Downloads/saffron_lora_adapter.zip mlflow/adapter/

# 3. Tracking server + registry (terminal 1) -> UI at http://localhost:5000
mlflow/start_tracking_server.sh

# 4. Log + register (uses mlflow/adapter/; with no adapter it registers the BASE model, so you're never blocked)
.venv/bin/python mlflow/register_model.py

# 5. Serve (terminal 2) and start the metrics wrapper (terminal 3)
mlflow/serve_model.sh
.venv/bin/uvicorn main:app --app-dir mlflow/wrapper --host 0.0.0.0 --port 8080
```

Sample request (through the wrapper; use port 5001 to hit MLflow directly):

```bash
curl -s localhost:8080/invocations -H 'Content-Type: application/json' -d '{
  "dataframe_records": [{
    "system_prompt": "You are the customer assistant for Saffron Table. Answer only from the CONTEXT and cite pages as (Page N).",
    "user_prompt": "CONTEXT:\n[Page 3] Chicken Karahi - Half kg (serves 2) PKR 2,450; Full kg (serves 4) PKR 4,650\n\nQUESTION: How much is the Chicken Karahi?"
  }],
  "params": {"max_new_tokens": 96}
}'
# -> {"predictions": ["The Chicken Karahi costs PKR 2,450 for half kg ... (Page 3)."]}
curl -s localhost:8080/metrics | grep ^model_
```

**Design notes**
- *No merged copy on disk:* MLflow stores the code, the adapter (~35 MB) and the base model ID. At load time the base
  model comes from the shared Hugging Face cache (`HF_HOME`, downloaded once), the adapter is merged in memory, and
  the model is quantized to **int8** layer by layer. `QUANTIZATION=bf16|fp32` switches this.
- *int8, measured on this laptop (i7-8th gen, real 450-510-token RAG prompts):*

  | Variant | Output | Time per answer | Resident RAM |
  |---|---|---|---|
  | int8 on all linear layers (per-tensor or per-channel) | gibberish | - | 2.7 GB |
  | **int8 per-channel, `down_proj` kept fp32 (used)** | correct | **11-18 s** | **3.7 GB** |
  | bf16, no quantization | correct | ~58 s | ~0.4 GB anon + 3 GB file-mapped |

  Dynamic int8 also quantizes *activations* at runtime, and Qwen2.5's MLP `down_proj` input has huge outlier
  activations, so that layer must stay fp32 (`KEEP_FP32` in `mlflow/qwen_pyfunc.py`). Loading also forces a
  garbage collection after each layer; without it, leftover fp32 copies pushed RAM to 7.9 GB.
- *LoRA merge at load time, layer by layer in fp32:* merging the whole model up front in bf16 peaked at 5.9 GB
  and the lost precision gave a wrong price ("PKR 4,650 for half kg"). Merging each layer's adapter in fp32 just
  before quantizing that layer peaks at **3.8 GB**, loads in about 40 s, and matches the bf16+LoRA reference answers.
- *Measured results:* LoRA vs base on the 26 held-out questions (Colab, bf16): citation accuracy 0.15 -> 1.00,
  refusal accuracy 0.00 -> 0.67, fact accuracy 0.80 -> 0.90, false refusals 0 -> 0. Known weakness: list questions
  ("Which desserts contain nuts?") tend to name only one matching item.
- `torch.ao.quantization` is deprecated upstream (moving to `torchao`) but works in the pinned torch 2.16. If you need
  more speed, a GGUF build with llama.cpp is the next step.
- *Metrics wrapper:* `mlflow models serve` has no Prometheus endpoint, so a FastAPI sidecar proxies `/invocations` and
  exposes `/metrics` (`model_requests_total`, `model_request_latency_seconds`, `model_errors_total`,
  `model_inflight_requests`, `model_upstream_up`) plus `/health`.
- *Colab and MLflow:* Colab can't reach the MLflow server inside WSL, so the notebook logs to its own `mlruns` and puts a
  `training_summary.json` (hyper-parameters, loss curve, base-vs-LoRA eval metrics) into the zip; `register_model.py`
  replays it into the local tracking server in the same run as the registered model.

### 6. Run locally with Docker Compose

Seven services on one network (`llm-net`), all built from one shared base image:

| Service | Image | Role | Limits |
|---|---|---|---|
| `chromadb` | `chromadb/chroma:1.5.9` | vector store, data in volume `chroma_data` | 1 CPU / 512 MB |
| `mlflow` | `saffron-mlflow` | tracking server + model registry (sqlite + artifacts in volume `mlflow_data`) | 1 CPU / 1 GB |
| `model-register` | `saffron-mlflow` | one-shot: registers base + LoRA adapter as `qwen-restaurant-assistant@production` (skipped if the alias exists) | 512 MB |
| `model-serving` | `saffron-mlflow` | `mlflow models serve` of `@production`, int8, port 5001 (internal) | 4 CPU / 5 GB |
| `model-wrapper` | `saffron-wrapper` | FastAPI proxy in front of serving: `/invocations`, `/health`, Prometheus `/metrics` | 0.5 CPU / 256 MB |
| `ingest` | `saffron-app` | one-shot: chunks the PDF and loads ChromaDB | 1 GB |
| `app` | `saffron-app` | Streamlit UI (8501) + app metrics (9100) | 1 CPU / 1.5 GB |

The Hugging Face cache (`models/hf_cache`: Qwen + MiniLM, about 3 GB) is **bind-mounted
read-only** into every container that needs it, with `HF_HUB_OFFLINE=1`. No model is
baked into an image and nothing is downloaded at runtime.

```bash
cd ~/LLM-Deployment
scripts/check_disk.sh                       # wants >= 8 GB free before building
scripts/build_images.sh                     # base, app, mlflow, wrapper (TAG=latest by default)
docker compose -f docker/docker-compose.yml --env-file .env up -d
docker compose -f docker/docker-compose.yml ps        # wait until model-serving is "healthy" (~1 min)
```

Open from Windows: http://localhost:8501 (Streamlit), http://localhost:5000 (MLflow UI),
http://localhost:8080/metrics (model metrics), http://localhost:9100/metrics (app metrics).
WSL2 forwards `localhost` ports to Windows automatically.

Quick checks:

```bash
docker compose -f docker/docker-compose.yml logs model-register     # "Registered ... version 1" or "already registered"
docker compose -f docker/docker-compose.yml logs model-serving | grep Loaded   # "(lora, int8) in ~50s"
curl -s localhost:8080/health
docker stats --no-stream
```

Stop with `docker compose -f docker/docker-compose.yml down` (keeps volumes). Add `-v` to also
delete the ChromaDB index and the compose MLflow registry; both are rebuilt on the next `up`.

**Measured (this machine)**

| Item | Value |
|---|---|
| `saffron-base` | 2.22 GB (Python 3.12 slim + CPU torch + transformers) |
| `saffron-wrapper` / `saffron-mlflow` / `saffron-app` | 2.23 / 2.90 / 3.03 GB, but they share the base layers: `docker system df` shows **4.5 GB for all images** |
| Build cache after the first build | 6.9 GB. `scripts/cleanup.sh` keeps cache used in the last 7 days, because the pip-install stages live only there and rebuilding them re-downloads ~1.5 GB from PyPI; `--all-cache` frees it all |
| model-serving memory | peak ~4.7 GB of the 5 GB limit while loading (includes page cache), ~3.8 GB steady |
| MLflow server memory | ~600 MB with 2 workers |
| Latency | 14-35 s per answer on 4 CPU threads |

**Design notes and trade-offs**

- *One base image, multi-stage:* each service image installs only its extras with
  `pip install --prefix=/opt/extra` in a build stage and copies that folder onto the base, so
  the ~2.2 GB torch layer is stored once.
- *MLflow 3.x server hardening:* the server rejects requests whose `Host` header is not
  allowed ("Invalid Host header - possible DNS rebinding attack"), so compose passes
  `--allowed-hosts mlflow,mlflow:5000,localhost,...`. MLflow 3 also starts a background job
  runner (huey consumers, ~200 MB each), which caused an OOM kill at 1 GB. It is disabled
  with `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`; we do not use MLflow jobs.
- *Two registries:* the compose stack has its own MLflow registry (volume `mlflow_data`),
  separate from the host one in `mlflow/mlflow.db`. `model-register` fills it from
  `mlflow/adapter/` on the first `up`.
- *int8 is fragile on near-ties (found in testing):* "What time do you open on Friday?"
  is in the training set, and bf16 + LoRA answers it correctly. With int8 the answer
  depends on the CPU thread count: 2 and 4 threads give "2:00 PM", while 3 threads (the
  container default; torch uses physical cores) and 6 threads answer with the
  weekend-breakfast hours. Same prompt, same weights; only the order of the int8 sums
  changes, and greedy decoding flips between two near-equal next tokens. Pinning a thread
  count would fix this one question by luck, not make int8 robust, so it is left at the
  default and reported here.
- *Measured end to end in Compose (full pipeline: retrieval gate + int8 LoRA + grounding
  check) on the 26-question eval set:* **21/26 correct** (16/20 answers, 5/6 refusals).

  | Question | Compose (int8) | Colab (bf16 LoRA) | Cause |
  |---|---|---|---|
  | Is the Chana Masala vegetarian? | "No, ... non-vegetarian" (wrong) | "vegan" (right) | int8 |
  | Do you cater weddings? | refused (wrong) | answered | int8 |
  | How far in advance must catering be booked? | right fact, cites Page 1 instead of 5 | right | int8 |
  | Allergens in Mutton Yakhni Shorba? | "gluten" (it has none) | same error | LoRA |
  | Calories in Gulab Jamun? (not in menu) | invents "180 calories" | invents "800" | LoRA; grounding check only catches "we don't serve X" claims |

  So int8 costs about 3 of 26 compared with bf16. The allergen and dietary mistakes are the
  serious ones for a restaurant: **do not rely on this assistant for allergy information**
  (the menu itself tells guests to ask staff). Possible fixes, not yet done: answer
  allergen/dietary questions straight from `data/menu_facts.json`, add more "contains none"
  and numeric-refusal examples to the LoRA dataset, or serve bf16 if RAM allows.
- *Startup order:* `depends_on` with `service_healthy` / `service_completed_successfully`
  runs mlflow, then register, then serving; and chromadb, then ingest, then app.

### 7. CI/CD with Jenkins

Jenkins runs as a container (`jenkins/`) next to Docker, configured entirely as code:

| File | What it does |
|---|---|
| `jenkins/Dockerfile` | Jenkins LTS 2.580.3 (JDK 21) + Docker CLI 29.10.2 + buildx + kubectl 1.38.0 + pinned plugins |
| `jenkins/plugins.txt` | pinned plugins (pipeline, git, credentials binding, JUnit, JCasC, Job DSL, ...) |
| `jenkins/casc.yaml` | admin user (password from `.env`), security, and the `saffron-table` pipeline job |
| `jenkins/docker-compose.yml` | the container: named volume `jenkins_home`, host Docker socket, host network, 1.5 GB limit |
| `Jenkinsfile` | the pipeline |
| `docker/Dockerfile.test` | test image: shared base + app/wrapper packages + pytest |

**Pipeline** (`Jenkinsfile`, declarative):

1. **Checkout**: `checkout scm` from GitHub (`main`).
2. **Build**: `scripts/build_images.sh $BUILD_NUMBER` builds base, app, mlflow and wrapper
   tagged with the build number (and moves the local `:latest`), then the test image.
3. **Test**: `pytest` in the test image, offline (`--network none`). The host HF cache is
   mounted read-only so the real-embedding tests run; results go to the JUnit "Tests" tab.
4. **Push** (parameter `PUSH`, default on): logs in with credential **`dockerhub-creds`**,
   pushes `areeba428/saffron-*:<build>` and `:latest`, logs out. The login uses a per-build
   `DOCKER_CONFIG` folder that is deleted afterwards, so no token stays on disk.
5. **Deploy** (parameter `DEPLOY`, default off until Task 6): `scripts/deploy_k8s.sh
   <build>` with credential **`kubeconfig-llm`**.
6. **post**: `always` removes the build-number tags and dangling images on the host (disk
   stays flat) and records test results; `failure` prints the usual causes per stage.

**Start Jenkins**

```bash
cd ~/LLM-Deployment
grep JENKINS .env                     # admin user + generated password (only in .env, gitignored)
docker compose -f jenkins/docker-compose.yml --env-file .env up -d --build
docker logs -f jenkins                # wait for "Jenkins is fully up and running", then Ctrl+C
```

Stop it (job, history and credentials stay in the `jenkins_home` volume):

```bash
docker compose -f jenkins/docker-compose.yml --env-file .env down
```

Always pass `--env-file .env`: Compose otherwise looks for `.env` next to the compose file and
stops with "required variable JENKINS_ADMIN_PASSWORD is missing a value".

Open http://localhost:8090 in Windows and log in with `JENKINS_ADMIN_USER` /
`JENKINS_ADMIN_PASSWORD` from `.env`. The job `saffron-table` already exists.

**Add the Docker Hub credential (once)**

1. On https://hub.docker.com: Account settings > Personal access tokens > Generate, with
   *Read & Write* access. Copy the token. Use a token, not your account password.
2. In Jenkins: Manage Jenkins > Credentials > System > Global credentials > **Add Credentials**:
   Kind *Username with password*, Username `areeba428`, Password = the token,
   **ID `dockerhub-creds`** (exactly this ID; the Jenkinsfile refers to it).

The `kubeconfig-llm` credential is added in section 8, once Minikube is running.

**Run it**: open `saffron-table` > *Build with Parameters*. Leave `DEPLOY` off for now. The
first successful run (build #3 here) took **31 min**, almost all of it the one-time Docker Hub
upload (compressed: base 483 MB, app 698 MB, mlflow 631 MB, wrapper 484 MB, mostly shared
layers) at ~0.5 MB/s. Build + Test from cache take about 1 minute; later pushes only upload
changed code layers.

**Trade-offs (honest)**

- *Docker socket = root on the host.* Anyone who can run a Jenkins job can control the host's
  Docker. Fine for a single-user lab; in a team you would use rootless agents or Kaniko/BuildKit.
- *Builds run on the controller* (`numExecutors: 1`, no agents) to save RAM. Jenkins shows a
  warning about this; separate agents are the production pattern.
- *Host networking* lets Jenkins reach the Minikube API server directly and keeps the UI on
  `localhost:8090` without port mapping. The container shares the host network namespace.
- *The admin password* is passed as an environment variable from `.env`, so it is visible in
  `docker inspect jenkins`. Acceptable locally; use Docker secrets or an SSO realm in production.
- *One build at a time* (`disableConcurrentBuilds`): builds share one Docker daemon and disk.

### 8. Deploy to Minikube

Everything runs in namespace `saffron` on the Minikube profile **`llm`** (4 CPUs, 7 GB RAM; started at 6 GB, raised in Task 7, see section 9;
Kubernetes v1.37.0, docker driver). Other profiles on the machine are never touched: every
`minikube` command below passes `-p llm`.

| Manifest (`k8s/`) | Objects | Requests / limits |
|---|---|---|
| `00-namespace.yaml` | Namespace `saffron` | |
| `01-config.yaml` | ConfigMap `saffron-config` (all non-secret settings) | |
| `secret.example.yaml` | Secret `saffron-secrets` placeholder (**not** applied by kustomize) | |
| `10-chromadb.yaml` | PVC 1Gi, Deployment, Service :8000 | 100m/192Mi - 500m/512Mi |
| `20-mlflow.yaml` | PVC 1Gi (sqlite + artifacts), Deployment, Service :5000 | 100m/384Mi - 1/768Mi |
| `30-model-register-job.yaml` | Job: registers `qwen-restaurant-assistant@production` if missing | 100m/192Mi - 1/512Mi |
| `40-model-serving.yaml` | Deployment (Recreate), Service :5001 | 1500m/3328Mi - 3/4608Mi |
| `50-model-wrapper.yaml` | Deployment, Service :8080 (metrics) | 50m/64Mi - 500m/192Mi |
| `60-ingest-job.yaml` | Job: PDF -> ChromaDB | 200m/384Mi - 1/1Gi |
| `70-app.yaml` | Deployment, Service **NodePort 30851** (+ :9100 metrics) | 200m/512Mi - 1/1280Mi |
| `kustomization.yaml` | lists the above | |

Every container has requests and limits; every long-running one has readiness and liveness
probes (model-serving also a startup probe, because loading takes about a minute).

**Shared model cache, no copies.** The profile is created with the repo bind-mounted into the
node, and pods use `hostPath` volumes for `models/hf_cache` (read-only) and `mlflow/adapter`:

```bash
# once (stop the Compose stack and Jenkins first to free RAM)
minikube start -p llm --driver=docker --container-runtime=docker --cpus=4 --memory=7168 \
  --kubernetes-version=v1.37.0 --mount --mount-string="$HOME/LLM-Deployment:/llm-repo" \
  --extra-config=kubelet.system-reserved=cpu=2,memory=3Gi
docker update --cpus=4 --memory=7g --memory-swap=7g llm   # see below: real 4-CPU limit, no swap
kubectl get node llm -o jsonpath='{.status.allocatable}'   # expect cpu 4, memory ~6.7Gi
```

Two docker-driver surprises, found while setting this up:

- *The memory limit is enforced on the node container, the 4 CPUs were not*
  (`docker inspect llm` showed no CPU quota). `docker update --cpus=4 llm` fixes that and is
  kept across `minikube stop/start`.
- *Kubernetes saw the whole WSL VM* (6 CPUs, 10 GB) as allocatable, so pod requests could not
  protect the node. `kubelet.system-reserved` subtracts the difference: with 7 GB,
  `cpu=2,memory=3Gi` gives **4 CPUs / 6.7 GiB allocatable** (it was `memory=4Gi` / 5.7 GiB at 6 GB).
  minikube also allowed the node as much swap again as memory; `--memory-swap=7g` turns that off,
  so a shortage shows up as an OOM kill instead of a model that slowly swaps. If you add it to an existing profile, the kubelet
  needs a restart: `docker exec llm sh -c 'systemctl daemon-reload && systemctl restart kubelet'`.

`--mount-string` only takes effect when the profile is **created**. If you ever recreate it,
use the same command (`minikube delete -p llm` first).

**Deploy**

```bash
cd ~/LLM-Deployment
scripts/deploy_k8s.sh            # deploys :latest; Jenkins passes the build number
kubectl -n saffron get pods
```

`deploy_k8s.sh` copies the images from your Docker into the node (one `docker save | docker
load`, so the shared base layers are copied once), creates the Secret placeholder if missing,
re-creates the two Jobs, applies `k8s/` with the image tag, and waits for every rollout.
The manual equivalent of the image step is:

```bash
minikube -p llm image load areeba428/saffron-app:latest
minikube -p llm image load areeba428/saffron-mlflow:latest
minikube -p llm image load areeba428/saffron-wrapper:latest
minikube -p llm image load chromadb/chroma:1.5.9
kubectl apply -k k8s/
```

(`minikube image load` saves each image separately, so the 2 GB base is copied three times;
the script avoids that.)

**Open it from Windows**

```bash
kubectl -n saffron port-forward svc/app 8501:8501            # then http://localhost:8501
kubectl -n saffron port-forward svc/mlflow 5000:5000         # MLflow UI: http://localhost:5000
# or: minikube -p llm service app -n saffron --url           # prints a random 127.0.0.1 port
```

With the docker driver the node IP (192.168.49.x) is only reachable inside WSL, so the
NodePort is not directly reachable from Windows; `port-forward` and `minikube service` open
a tunnel on WSL's `localhost`, which WSL forwards to Windows.

**Secret** (optional; all models are cached and `HF_HUB_OFFLINE=1`):

```bash
kubectl -n saffron create secret generic saffron-secrets --from-literal=HF_TOKEN=hf_xxx \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl -n saffron rollout restart deploy/app deploy/model-serving
```

**Deploy from Jenkins**

1. Create a kubeconfig that Jenkins can use (certificates embedded, node IP as server):
   ```bash
   NODE_IP=$(minikube -p llm ip)
   kubectl config view --flatten --minify --context llm \
     | sed -E "s#server: https://127.0.0.1:[0-9]+#server: https://$NODE_IP:8443#" > /tmp/kubeconfig-llm
   grep server: /tmp/kubeconfig-llm          # https://192.168.49.2:8443
   ```
   Your own kubeconfig uses `https://127.0.0.1:<random port>`, which changes on every
   `minikube start`; the node IP and port 8443 stay the same (and are in the API server
   certificate), so the Jenkins credential keeps working.
2. Jenkins > Manage Jenkins > Credentials > Global > Add Credentials: Kind **Secret file**,
   upload `/tmp/kubeconfig-llm` (from Windows: `\\wsl$\llm\tmp\kubeconfig-llm`),
   ID **`kubeconfig-llm`**. Then `rm /tmp/kubeconfig-llm`.
3. *Build with Parameters* with `DEPLOY` checked. Jenkins (host network) reaches the API
   server at the node IP and loads the images into the node through the Docker socket.

**Stop / start / remove**

```bash
minikube -p llm stop          # keeps everything (PVCs, images); frees the 7 GB
minikube -p llm start         # pods come back by themselves
kubectl delete namespace saffron    # remove the app (and its PVC data)
```

**Measured (first deploy, this machine, node at 6 GB)**

| Item | Value |
|---|---|
| `scripts/deploy_k8s.sh` first run | 4 min 42 s (image copy into the node + model registration + model load) |
| Model load in the pod | 56 s (LoRA merged, int8) |
| Node memory, idle | 4.8 GiB real (anon) of 6 GiB, plus ~1 GiB reclaimable page cache |
| Node memory after questions | 5.0 GiB real: the app loads the embedding model on the first question |
| Per pod | model-serving ~3.8 GiB real, mlflow 395 MiB, wrapper 41 MiB, chromadb 22 MiB, app ~0.6 GiB |
| Answers | 20-31 s with the model on 3 CPUs; gate refusals instantly |
| Restarts | 0 |
| Jenkins build #4 (Build, Test, Push, Deploy) | 4 min 37 s; all pods on tag `4`, 0 restarts |

So the 6 GB profile works for the app alone. The ~1 GB that seemed left for Task 7 (Prometheus +
Grafana) was not enough in practice; the node was raised to 7 GB (section 9). Because
of that, `app` and `model-serving` use the `Recreate` strategy: a second pod during a rolling
update would not fit. Expect a short outage (app: seconds; model: about a minute) per deploy.

Known answer error seen after build #4: "What time do you close on Saturday?" was answered
with the Eid holiday closures instead of 12:00 AM (midnight). Same int8 / LoRA limitation as in
section 6, not a deployment problem.

Note: `kubectl apply -k k8s/` deploys the `:latest` tags. After Jenkins deployed build N, use
`scripts/deploy_k8s.sh N` to re-apply the same build.

### 9. Monitoring

Prometheus v3.17.0 and Grafana 13.3.3 run in namespace `monitoring` on the same Minikube
profile. Everything is provisioned from files in `k8s/monitoring/`; nothing is clicked together
in the UI.

| What | Source | How it is collected |
|---|---|---|
| Request rate, refusal rate, error rate, end-to-end / retrieval / generation latency, best-chunk similarity | app `rag_*` metrics (`app/metrics.py`, port 9100) | pod annotation `prometheus.io/scrape` |
| Model inference latency, errors by kind, in-flight requests, model reachable | wrapper `model_*` metrics (port 8080) | pod annotation |
| Pod CPU and memory | kubelet cAdvisor `/metrics/cadvisor` | kubelet scrape (ServiceAccount + RBAC) |
| Up/down of every container, incl. ChromaDB, MLflow and model serving (no `/metrics` of their own) | kubelet `/metrics/probes` (readiness probe results) | kubelet scrape |

| File | Purpose |
|---|---|
| `prometheus.yml` | scrape config (3 jobs + self); cAdvisor series filtered to what the dashboard uses |
| `10-prometheus-rbac.yaml` | read-only ServiceAccount/ClusterRole for discovery and kubelet metrics |
| `12-prometheus.yaml` | PVC 2Gi, retention 3 days / 1 GB, 100m/256Mi - 500m/512Mi |
| `22-grafana.yaml` | Grafana, admin from Secret `grafana-admin`, 50m/128Mi - 500m/320Mi, no persistent state |
| `grafana-datasources.yaml`, `grafana-dashboards.yaml` | provisioned data source (uid `prometheus`) and dashboard provider |
| `dashboards/saffron-table.json` | the dashboard (17 panels), also Grafana's home page |
| `kustomization.yaml` | turns the files into ConfigMaps; a changed file restarts the pod |

**Deploy and open**

```bash
cd ~/LLM-Deployment
scripts/deploy_monitoring.sh
kubectl -n monitoring get secret grafana-admin -o jsonpath='{.data.admin-password}' | base64 -d; echo
kubectl -n monitoring port-forward svc/grafana 3000:3000        # http://localhost:3000 (user admin)
kubectl -n monitoring port-forward svc/prometheus 9090:9090     # http://localhost:9090 (Status > Targets)
kubectl -n saffron port-forward svc/app 8501:8501               # ask questions to create traffic
```

The Grafana password is `GRAFANA_ADMIN_PASSWORD` from `.env`, or random if that is still
`change-me`; either way it only exists in the cluster Secret. To change it:
`kubectl -n monitoring delete secret grafana-admin`, edit `.env`, rerun the script, then
`kubectl -n monitoring rollout restart deploy/grafana`.

**Dashboard "Saffron Table - RAG assistant"**

- *Health*: UP/DOWN per container (readiness probes), model reachable, scrape targets up.
- *Traffic and quality*: requests/min by outcome; error rate (app and model); refusal rate,
  split by reason (`low_similarity`, `model`, `ungrounded`).
- *Latency*: end-to-end p50/p95; model p50/p95 (app and wrapper view); retrieval p50/p95.
- *Resources*: CPU and memory per pod; model requests in flight; median best-chunk similarity.

**Honest limits**

- The `rag_*` metrics live in the Streamlit server process, so they only move when someone
  uses the UI. Questions run with `kubectl exec ... python` (as in the tests above) go through
  the model wrapper (so `model_*` panels move) but not through the app's counters.
- Rates use 5-minute windows. With a few questions per hour, graphs are sparse and p95 is
  rough; that is the nature of a demo with 20-30 s answers.
- A pod that no longer exists shows "No data" in the UP/DOWN panel rather than DOWN. Proper
  absent-target alerting would need kube-state-metrics and Alertmanager, left out to save RAM.
- Metrics are counted per pod and reset when a pod restarts (normal for Prometheus counters;
  `rate()` handles it).

**Found and fixed while setting this up**

- *App metrics were missing until someone opened the page.* `app/streamlit_app.py` starts the
  metrics server, but Streamlit runs that script only for a browser session, so after every pod
  restart Prometheus saw the app as down ("connection refused" on :9100). The container now
  starts through `python -m app.run`, which starts `/metrics` first and then Streamlit in the
  same process (so the page and the exporter share the same counters).
- *cAdvisor labels only the pod-level cgroup* with the docker runtime (cri-dockerd): series
  with `container!=""` carry no pod/namespace labels. The CPU/memory panels use the pod-level
  series (`container="", pod!=""`).
- *Grafana 13 is heavy:* a 1.5 GB image (5 min to pull here) and 1-3 min to start, ~300 MiB
  RAM. With 320Mi / 0.5 CPU it was killed by its liveness probe in a loop. Now 512Mi / 1 CPU
  with a startup probe, and `Recreate` so two Grafanas never run at once. While it was crash
  looping, the API server got slow enough that minikube's storage-provisioner lost its lease
  and restarted: a sign of how little slack the 6 GB node has during heavy start-ups.
- *`deploy_k8s.sh` skipped a rebuilt `:latest`*, because it checked image names. It now compares
  content (layers + command + env); image IDs differ between the host's containerd image store
  and the node's classic Docker store, so they cannot be compared directly.

**Measured**

| Item | Value |
|---|---|
| Prometheus | ~70 MiB, 5 targets up (prometheus, app, model-wrapper, kubelet cAdvisor, kubelet probes) |
| Grafana | ~280 MiB; 1-3 min to become ready |
| Node memory with everything | ~5.7 GiB real; at 6 GB that left ~450 MB for file cache |

**Why the node was raised from 6 GB to 7 GB.** With Prometheus and Grafana added, the 6 GB node
had too little room left for file cache: the kernel kept dropping and re-reading program and
model pages. Measured with the node's pressure counters (`/sys/fs/cgroup/memory.pressure`):

| | 6 GB node | 7 GB node |
|---|---|---|
| Time stalled on memory ("full", 60 s average) | 34.6 % | 0.5-1.2 % |
| Retrieval (embed question + ChromaDB) | 7-8 s | 0.09-0.26 s |
| Answer (end to end) | ~58 s | 22-34 s |
| API server | TLS handshake timeouts under load | normal |

Change applied live, no restart (the profile config was updated too, so it sticks):
`docker update --memory=7g --memory-swap=7g llm` and `kubelet.system-reserved=cpu=2,memory=3Gi`.
WSL keeps ~2.7 GB for itself, so run Jenkins or the Compose stack only with Minikube stopped
(`minikube -p llm stop`), or stop Grafana (`kubectl -n monitoring scale deploy/grafana --replicas=0`).

## Disk-space tips

The whole project is budgeted at about 30 GB.

- `scripts/check_disk.sh` reports the **real** free space. Inside WSL, `df -h /` shows the
  virtual disk's maximum size (about 1 TB), not what is free on the Windows drive.
- `scripts/cleanup.sh` prunes Docker build cache older than 7 days (`--all-cache`: all of it)
  and dangling images; `--minikube` also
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
| Compose service `Exited (137)` / OOMKilled | Check `docker stats`; raise its `mem_limit` in `docker/docker-compose.yml`. model-serving needs ~5 GB; close other memory-heavy programs or give WSL more RAM in `.wslconfig`. |
| `Invalid Host header` from MLflow | Add the hostname you use to `--allowed-hosts` of the mlflow server command. |
| Jenkins: `permission denied` on docker.sock | `DOCKER_GID` in `.env` must match `getent group docker \| cut -d: -f3`; recreate the container. |
| Jenkins Push: `unauthorized` | The `dockerhub-creds` credential is missing or wrong; use a Docker Hub access token with write access. |
| Pod `Pending` with "Insufficient memory" | The node is full: `kubectl describe node llm` (Allocated resources). Stop other workloads or lower requests; don't raise the profile above what WSL can give. |
| Pod `OOMKilled` / node very slow | `docker exec llm sh -c 'grep ^anon /sys/fs/cgroup/memory.stat'` shows real node memory. The model needs ~3.8 GiB; stop the Compose stack (it uses the same RAM). |
| Jenkins Deploy: `Cluster unreachable` | Minikube not running (`minikube -p llm status`), or the `kubeconfig-llm` credential points at `127.0.0.1:<port>` instead of the node IP (README section 8). |
| Grafana pod restarting, never Ready | Slow start (1-3 min): check `kubectl -n monitoring describe pod -l app.kubernetes.io/name=grafana`; the startup probe allows 5 min. OOMKilled -> it needs ~300 MiB. |
| Prometheus target `app` down | Pod not running, or an old image that starts metrics only on the first page visit: rebuild and redeploy (`python -m app.run` entry point). |
| Dashboard panels "No data" | The `rag_*` panels need questions asked in the UI; rates use a 5-minute window. Check Prometheus > Status > Targets. |
| Menu PDF has 6 pages | Content overflowed a page (page 4 is nearly full). Shorten text or adjust styles in `scripts/generate_menu_pdf.py`, then rerun the verifier. |

_More entries (memory limits, slow CPU inference, loading images into Minikube) are added with the tasks they relate to._
