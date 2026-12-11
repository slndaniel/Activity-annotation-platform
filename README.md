# Activity annotation platform

A platform that turns raw accelerometer recordings into labelled activity data with a human in the loop. A model
pre-labels every 5-second window of a recording; an annotator accepts or corrects the suggestion, starting with the
windows the model is least sure about; every 100 new annotations a new model is trained, and it only replaces the
current one (the *champion*) when it scores higher on held-out people. The annotations are also the live measure of
the model's quality.

The data are two public datasets with the same sensor setup (one sensor on the lower back, one on the thigh):
[HARTH](https://archive.ics.uci.edu/dataset/779/harth) (22 adults, the training population) and
[HAR70+](https://archive.ics.uci.edu/dataset/780/har70) (18 adults aged 70-95, the "new upload" with a different way
of moving). The pool labels of both are hidden from the platform and only used by a simulated annotator.

```
 data/raw ─► preprocessing ─► features (161 per window) ─► training ─► MLflow: champion
                                        │                                   ▲      │
                                        ▼                                   │      ▼
 Airflow, hourly:   ingest (windows → MySQL) ─► retrain (gate) ──────────────┘   prelabel (all windows)
                                                                                    │
 FastAPI in Compose :8000 ◄── annotation page, /tasks/next, /annotations ◄───────────┤
 FastAPI in kind :8001, 2 pods ◄── the same, each pod polls the champion ◄───────────┘
        │  /metrics                               Pushgateway ◄── batch metrics
        ▼                                              │
 Prometheus ─► Alertmanager                            ▼
        └────► Grafana dashboard ◄──────────────── Prometheus
```

## Requirements

- Linux, or Windows with WSL 2 (tested on Ubuntu 24.04 in WSL), with `make`, `wget` and `unzip`.
- Python 3.13.
- Docker Desktop with WSL integration (or Docker Engine on Linux), at least 8 GB of memory for Docker.
- [kind](https://kind.sigs.k8s.io/) and `kubectl`, for the Kubernetes part.
- About 12 GB of free disk space and an internet connection (data and images).
- Free ports: 3000, 3306, 5000, 8000, 8001, 8080, 9090, 9091, 9093 (and 3307 for the integration tests).

Run all commands from the repository folder.

## Quick start

```bash
# 1. Python environment
python3.13 -m venv .venv
source .venv/bin/activate
make install

# 2. Data: download HARTH and HAR70+, preprocess and compute the features (~5 min)
make data

# 3. The first model, registered in MLflow as champion (~1 min).
#    "make train" also runs the window experiment that chose 5 s windows and purity 0.8 (~30 min on 12 cores).
make train-fast

# 4. The platform in Docker Compose: MySQL, MLflow, the API, Airflow and the monitoring (first build ~10 min)
make up

# 5. The API in Kubernetes (kind): 2 replicas that use the MySQL and MLflow of step 4
#    (~5 min: deploy copies the 2 GB image into the cluster)
make kind-up
make deploy
```

Airflow (http://localhost:8080) runs the DAG **annotation_platform** by itself as soon as it starts, and then every
hour; ▶ runs it once more. It registers the windows in MySQL, checks whether retraining is due and pre-labels all
~65,000 windows (~2 min). Once its three tasks are green:

| What | Where |
|---|---|
| Annotation page (upload a recording, annotate windows) | http://localhost:8000 |
| The same API in Kubernetes (2 replicas) | http://localhost:8001 |
| API documentation (try every endpoint) | http://localhost:8000/docs |
| MLflow: experiments, model versions, champion | http://localhost:5000 |
| Grafana dashboard (no login) | http://localhost:3000 |
| Prometheus: targets and alerts | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |

### The annotation loop

```bash
make annotate ARGS="--count 200"    # the simulated annotator annotates 200 HAR70+ windows through the API
```

Options: `--dataset harth|har70plus`, `--strategy uncertainty|random`, `--count N`. Start the DAG again: retrain needs
at least 100 new accepted or relabelled windows (about a third of the hardest windows are "can't tell", which do not
count), trains a candidate, and promotes it only if it scores higher on the test people. Every
API replica picks up a new champion within a minute. Grafana shows the decisions, the acceptance rate (the share of
suggestions the annotator accepted), the retraining scores and the drift of HAR70+.

### Kubernetes (acceptance)

Step 5 created a one-node kind cluster, connected it to the network of Compose, loaded the image and rolled out 2
replicas of the API. `kubectl get pods` shows them. The API of the cluster is at http://localhost:8001 (`/health`
answers `"env": "acc"`). It uses the MySQL and MLflow of
Compose, so `make up` must run first. Prometheus finds the pods by itself (http://localhost:9090/targets, job
`api-kind`). Try `kubectl delete pod <name>`: Kubernetes starts a replacement and the other replica keeps serving.

### The learning-curve experiment

```bash
make learning-curve                    # uncertainty against random sampling, ~5 min on 12 cores
make learning-curve ARGS="--noise 0.1" # the same with 10% wrong annotations
```

It replays the annotation loop in memory: train, score, let the simulated annotator label the next 100 HAR70+ pool
windows, 20 rounds per strategy. Results: MLflow experiment `learning-curve` and `reports/learning_curve_noise_*.png`.

![Learning curve: macro F1 on the HAR70+ and HARTH test people against the number of annotated HAR70+ windows](reports/learning_curve_noise_0.0.png)

*Macro F1 on the test people against the number of annotated HAR70+ windows, without annotator mistakes. Trained on
HARTH alone, the model scores 0.95 on HARTH but 0.76 on older adults (solid lines at 0). Annotations close part of
that gap: random sampling reaches 0.82 after 2,000 windows, while uncertainty sampling levels off around 0.78,
because it keeps choosing the most ambiguous windows, such as transitions, instead of a representative sample. HARTH
stays at 0.95 (dashed lines): the new population does not make the model forget the old one. With only 5 test people,
single points vary by about 0.03, so the trend matters more than any one round.*

## Tests

```bash
make test           # unit tests with coverage (SQLite and temporary MLflow databases, no Docker needed)
make integration    # integration tests against a disposable MySQL in Docker (port 3307)
make format-check   # ruff
```

## Environments (DTAP)

The same image and code run everywhere; only settings differ. Every setting is an environment variable with the
prefix `HAR_` (see `src/config.py`), and `HAR_ENV` names the environment.

| Environment | Where | Configuration |
|---|---|---|
| Development | Local Python (`make api`, `make train`) and Docker Compose | defaults in `src/config.py` and `docker-compose.yml` |
| Test | `make test` (SQLite) and `make integration` (MySQL in `docker-compose.test.yml`) | test settings in `tests/` |
| Acceptance | The API in kind, 2 replicas, against the Compose services | `k8s/configmap.yaml` (`HAR_ENV=acc`) and a Secret for the database URL |
| Production | Not deployed. It would be a managed Kubernetes cluster with a managed MySQL, a secret store and an Alertmanager receiver (e-mail, Slack) | the same manifests with production values; `HAR_ENV=prod` refuses the development database password |

## How it handles failures

- **Batch:** every Airflow task retries twice and is idempotent (a rerun registers or predicts nothing twice). Files
  are written atomically. Tasks run with a low CPU priority, so training cannot starve Airflow.
- **Models:** a new model must beat the champion on the same test windows of both populations; every candidate is
  registered in MLflow. The API loads a new champion completely before switching, and keeps the old one if loading
  fails.
- **API:** answers 503 instead of crashing when MySQL is down; validates uploads and requests (422) and rejects
  duplicate annotations (409). In Kubernetes: readiness and liveness probes, 2 replicas, rolling updates without
  downtime, memory limits.
- **Monitoring:** 9 alert rules, such as an API that is down, errors, slow answers, replicas on different models,
  memory near the limit, a low acceptance rate, prediction drift and a batch pipeline that stopped.

## Repository

| Path | Contents |
|---|---|
| `src/` | preprocessing, windowing, features, training, ingest, prelabel, retrain, API, simulated annotator, monitoring, learning curve |
| `tests/unit`, `tests/integration` | the tests |
| `configs/split.yaml` | which people are seed, pool or test |
| `dags/` | the Airflow DAG |
| `k8s/` | kind cluster, Deployment, Service, ConfigMap, Prometheus access |
| `monitoring/` | Prometheus, alert rules, Alertmanager, Grafana data source and dashboard |
| `scripts/download_data.sh` | downloads the datasets |
| `reports/` | learning curves |

## Troubleshooting

- **A container does not start after WSL or Docker Desktop restarted:** use `make up`, not `docker compose start`;
  it recreates containers whose mounts are stale.
- **Airflow tasks fail with "permission denied" on the Docker socket (Linux, not Docker Desktop):**
  `DOCKER_GID=$(stat -c %g /var/run/docker.sock) make up`.
- **`/ready` answers 503:** there is no champion yet (run `make train-fast`) or MySQL is not up.
- **Training is very slow:** on battery, many laptops throttle the CPU.

## Clean up

```bash
make kind-down                                          # the cluster
make down                                               # the containers (data in MySQL stays)
docker volume rm "$(basename "$PWD" | tr 'A-Z' 'a-z')_mysql-data"   # also the annotations
```
