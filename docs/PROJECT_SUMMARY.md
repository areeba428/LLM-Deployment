# Project summary: Saffron Table RAG assistant

An end-to-end LLM deployment on a laptop with no GPU: a restaurant assistant that answers
only from a 5-page menu PDF, cites page numbers, and refuses everything else. It covers the
whole lifecycle, from fine-tuning and model registry through containers, CI/CD and Kubernetes
to monitoring. Every number below was measured on the target machine, an Intel i7 8th gen
with 16 GB RAM, of which WSL2 gets about 10 GB.

How to install and run everything: [README.md](../README.md).

## What it does

A customer asks a question in a Streamlit chat. The app finds the most relevant menu passages
and either refuses straight away or has a fine-tuned Qwen2.5-1.5B write an answer from those
passages, with page citations.

| Question | Answer |
|---|---|
| How much is the Chicken Karahi? | PKR 2,450 for half kg (serves 2) and PKR 4,650 for full kg (serves 4) (Page 3) |
| What payment methods do you accept? | Cash, Visa and Mastercard debit and credit cards, JazzCash, Easypaisa and bank transfer (Page 5) |
| Do you serve sushi? | Refused: the model claimed "we don't serve sushi", and the grounding check found no menu text to support that claim |
| What is the capital of France? | Refused instantly: no menu passage is similar enough, so the model is never called |

## Architecture

```
 Colab (L4 GPU)                       Laptop, CPU only (WSL2)
 ─────────────────                    ──────────────────────────────────────────────────────
 menu_facts.json + PDF                Streamlit app ──► MiniLM embeddings ──► ChromaDB (top 4)
   └► 80 train / 26 eval Q&A               │                                        │
        └► LoRA fine-tune (PEFT)           │  best similarity < 0.35 ──► refuse     │
             └► adapter zip (37 MB) ──►    │                                        ▼
                MLflow registry            └──► FastAPI wrapper ──► MLflow serving (Qwen2.5-1.5B
                qwen-restaurant-assistant       (/metrics)            + LoRA, int8, CPU)
                @production
                                      Jenkins: build ► test ► push (Docker Hub) ► deploy
                                      Minikube "llm": all of the above as pods
                                      Prometheus + Grafana: traffic, latency, refusals, CPU/RAM
```

| Layer | Choice |
|---|---|
| Model | Qwen/Qwen2.5-1.5B-Instruct + LoRA (r=8, all linear layers), int8 dynamic quantization on CPU |
| Retrieval | sentence-transformers all-MiniLM-L6-v2, ChromaDB 1.5.9, 49 chunks that never cross a page |
| MLOps | MLflow 3.18 tracking, model registry (alias `production`), `mlflow models serve` |
| Containers | One shared CPU-only base image (2.2 GB) with thin per-service layers, Docker Compose |
| CI/CD | Jenkins 2.580.3 in a container, configured as code, declarative Jenkinsfile |
| Orchestration | Kubernetes v1.37 on Minikube (docker driver), kustomize |
| Monitoring | Prometheus v3.17, Grafana 13.3, dashboard provisioned from git |

## How a wrong answer is prevented

Refusing correctly mattered as much as answering correctly, so there are three independent
layers:

1. **Retrieval gate.** If the best-matching menu passage scores below 0.35 (cosine similarity),
   the app refuses without calling the model. A keyword rescue keeps rare words like
   "JazzCash" from being refused (0.23 similarity, but the word is in the menu).
2. **Fine-tuned refusals.** About 20% of the LoRA training examples teach the exact refusal
   sentence for questions the context does not answer.
3. **Grounding check.** If the model claims "we do not serve X" and X appears nowhere in the
   retrieved passages, the answer is replaced with the refusal. Without this check, "Do you
   serve sushi?" got "No, we do not serve sushi (Page 3)", a confident citation for something
   the menu never says.

## Results

**Fine-tuning** (26 held-out questions, Colab bf16, base model vs. LoRA):

| Metric | Base | LoRA |
|---|---|---|
| Citation accuracy | 0.15 | **1.00** |
| Refusal accuracy | 0.00 | **0.67** |
| Fact accuracy | 0.80 | **0.90** |
| False refusals | 0 | 0 |

**Served end to end** (Docker Compose, the full pipeline with int8): **21 of 26 correct**
(16 of 20 answers, 5 of 6 refusals).

**Speed and size**

| Item | Value |
|---|---|
| Answer time on 3-4 CPU cores | 22-34 s (instant for gate refusals) |
| Model load (LoRA merge + int8) | ~50 s, peak 3.8 GB RAM |
| int8 vs. bf16 | ~3x faster |
| Images | 4 images, 4.5 GB on disk in total thanks to the shared base |
| CI pipeline | 31 min for the first push; ~5 min for build, test, push and deploy after that |
| Tests | 44 pytest tests, run offline in the pipeline |

## Engineering decisions and trade-offs

- **int8 on CPU instead of bf16.** It's 3x faster and fits in memory, but it costs about 3 of
  26 eval answers (below). The `down_proj` layers stay fp32: Qwen's activation outliers there
  turned int8 output into gibberish.
- **LoRA merged at load time, layer by layer, in fp32.** Only the base model and a 37 MB
  adapter are stored, never a merged copy. Merging everything at once in bf16 peaked at 5.9 GB
  and changed a price; merging layer by layer peaks at 3.8 GB and matches the reference.
- **One shared base image.** torch and transformers live in one 2.2 GB layer; each service adds
  10-800 MB. The model weights are mounted read-only from one shared Hugging Face cache, never
  copied into images or volumes.
- **A metrics wrapper.** `mlflow models serve` has no Prometheus endpoint, so a small FastAPI
  proxy adds one.
- **Jenkins with the host's Docker socket.** Simple, but it gives Jenkins root-level control of
  Docker on the host. Fine for a one-person lab; a team would use isolated build agents.
- **Images copied into Minikube, not pulled.** A single `docker save | docker load` copies the
  shared layers once, which is much faster than pulling 2 GB over the network.
- **`Recreate` instead of rolling updates** for the model, the app, Grafana and the databases.
  Two copies of the model never fit in memory, so each deploy costs a short outage.

## Problems found and fixed along the way

| Problem | Fix |
|---|---|
| int8 RAM peaked at 7.9 GB while loading | Free memory after each layer: 2.7 GB |
| Minikube ignored `--cpus=4`, and Kubernetes saw the whole 10 GB machine | Set the CPU limit on the node container; reserve the difference in the kubelet |
| The 6 GB node stalled on memory 35% of the time once monitoring ran | Raised the node to 7 GB: answers went from ~58 s back to 22-34 s |
| MLflow 3 was killed for lack of memory at 1 GB | Turned off its background job workers (1.4 GB to 0.6 GB) |
| MLflow rejected requests from Kubernetes probes ("Invalid Host header") | Allowed the in-cluster host names; probes send `Host: localhost` |
| App metrics only existed after the first page visit | New entry point `app/run.py` starts `/metrics` before Streamlit |
| The cleanup script deleted the build cache, forcing slow PyPI downloads again | Keep the last 7 days of build cache by default |
| The deploy script skipped a rebuilt `:latest` image | Compare image content, not names |
| Jenkins lost the job's build parameters on every restart | Declare them in the configuration-as-code file |

## Known limitations

- **Do not rely on it for allergy or dietary questions.** In the served eval it called the
  vegan Chana Masala "non-vegetarian" and listed gluten for a dish with no allergens. The
  menu itself tells guests to ask staff.
- **int8 is fragile on close calls.** "What time do you open on Friday?" is answered correctly
  at 2 and 4 CPU threads and wrongly at 3 and 6, with the same weights and prompt. "When do you
  close on Saturday?" was answered with the Eid holiday closures instead of midnight.
- **Made-up numbers can get through.** "How many calories are in the Gulab Jamun?" (not in the
  menu) was answered with an invented figure; the grounding check only catches "we don't serve
  X" claims.
- **List questions are incomplete.** "Which desserts contain nuts?" names only one dish.
- **One request at a time.** A single model worker on 3 CPU cores means that concurrent users
  wait in a queue.
- **Tight memory.** The 7 GB node leaves WSL about 2.7 GB, so Jenkins or the Compose stack
  should not run while Minikube is up.

## What would come next

1. Answer allergen and dietary questions straight from `data/menu_facts.json` instead of
   generating them.
2. Add more "contains none", list-style and numeric-refusal examples to the LoRA training data.
3. Extend the grounding check to numbers (prices, calories, times).
4. A GGUF build with llama.cpp for faster CPU answers, or bf16 on a machine with more RAM.
5. Alerting (Alertmanager and kube-state-metrics) for pods that disappear entirely.
