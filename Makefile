.PHONY: install test format format-check preprocess features train mlflow-ui db-up ingest prelabel api up down annotate retrain integration kind-up deploy kind-down learning-curve data train-fast

install:
	pip install -r requirements.txt

test:
	coverage run -m pytest tests/unit
	coverage report

format:
	ruff format .
	ruff check --fix .

format-check:
	ruff format --check .
	ruff check .

# Downloads the datasets and turns them into feature files: the input of training and of the platform (~5 min).
data:
	bash scripts/download_data.sh
	python -m src.preprocessing
	python -m src.features

preprocess:
	python -m src.preprocessing

features:
	python -m src.features

# The window experiment (9 combinations with cross-validation, ~30 min on 12 cores) and the champion.
train:
	python -m src.training

# Only the champion, with the combination that the window experiment chose: 5 s windows, purity 0.8 (~1 min).
train-fast:
	python -m src.training --min-purity 0.8

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

db-up:
	docker compose up -d --wait mysql

ingest:
	python -m src.ingest

prelabel:
	python -m src.prelabel

api:
	uvicorn src.api:app --reload

up:
	docker compose up -d --build --wait

down:
	docker compose down

annotate:
	python -m src.annotator $(ARGS)

retrain:
	python -m src.retrain

# e.g. make learning-curve ARGS="--noise 0.1". Results in MLflow and reports/.
learning-curve:
	python -m src.learning_curve $(ARGS)

# Starts the test MySQL, runs the integration tests and always removes the database again, keeping the test result.
integration:
	docker compose -f docker-compose.test.yml up -d --wait
	pytest tests/integration; status=$$?; docker compose -f docker-compose.test.yml down; exit $$status

CLUSTER = har-platform

# Creates the kind cluster with the repository mounted in its node, and connects the node to the network of Compose,
# so the pods reach MySQL and the MLflow server by name. Needs "make up" first.
kind-up:
	sed "s#PROJECT_DIR#$(CURDIR)#g" k8s/kind.yaml | kind create cluster --name $(CLUSTER) --config=-
	docker network connect har-platform $(CLUSTER)-control-plane

# Loads the current image into the cluster and rolls it out to both replicas, one by one. The image goes straight into
# the containerd of the node: "kind load docker-image" fails with the image store of Docker Desktop, which also lists
# platforms that are not on disk.
deploy:
	docker save --platform linux/amd64 har-platform:latest \
		| docker exec -i $(CLUSTER)-control-plane ctr --namespace=k8s.io images import --digests --snapshotter=overlayfs -
	kubectl create secret generic har-platform --dry-run=client -o yaml \
		--from-literal=HAR_DATABASE_URL=mysql+pymysql://har:$${MYSQL_PASSWORD:-har}@mysql:3306/annotations \
		| kubectl apply -f -
	kubectl apply -f k8s/configmap.yaml -f k8s/service.yaml -f k8s/prometheus.yaml
	kubectl create token prometheus --duration=8760h > monitoring/prometheus/kind-token
	sed "s#PROJECT_DIR#$(CURDIR)#g" k8s/deployment.yaml | kubectl apply -f -
	kubectl rollout restart deployment/har-api
	kubectl rollout status deployment/har-api

kind-down:
	kind delete cluster --name $(CLUSTER)
