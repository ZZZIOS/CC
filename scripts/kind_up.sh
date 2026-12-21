#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

docker build -t survival-nas-platform:dev services/api
docker build -t survival-nas-inference:dev services/inference
docker build -t survival-nas-training:dev services/training
if ! kind get clusters | grep -qx survnas; then
  kind create cluster --config kind/cluster.yaml
fi
kind load docker-image survival-nas-platform:dev --name survnas
kind load docker-image survival-nas-inference:dev --name survnas
kind load docker-image survival-nas-training:dev --name survnas
docker pull postgres:16.16-alpine
docker pull andrewgaul/s3proxy:4.3.0
docker pull registry.k8s.io/metrics-server/metrics-server:v0.7.2
kind load docker-image postgres:16.16-alpine --name survnas
kind load docker-image andrewgaul/s3proxy:4.3.0 --name survnas
kind load docker-image registry.k8s.io/metrics-server/metrics-server:v0.7.2 --name survnas

kubectl create namespace survival-nas --dry-run=client -o yaml | kubectl apply -f -

if ! kubectl -n survival-nas get secret survnas-postgres >/dev/null 2>&1; then
  PG_PASSWORD=$(openssl rand -hex 24)
  S3_ACCESS_KEY=$(openssl rand -hex 16)
  S3_SECRET_KEY=$(openssl rand -hex 32)

  kubectl -n survival-nas create secret generic survnas-postgres \
    --from-literal=POSTGRES_USER=survnas \
    --from-literal=POSTGRES_PASSWORD="$PG_PASSWORD" \
    --from-literal=POSTGRES_DB=survnas

  kubectl -n survival-nas create secret generic survnas-storage \
    --from-literal=S3_ENDPOINT=http://s3:9000 \
    --from-literal=S3_BUCKET=survnas \
    --from-literal=S3_ACCESS_KEY="$S3_ACCESS_KEY" \
    --from-literal=S3_SECRET_KEY="$S3_SECRET_KEY" \
    --from-literal=S3_REGION=us-east-1

  kubectl -n survival-nas create secret generic survnas-api \
    --from-literal=DATABASE_URL="postgresql://survnas:$PG_PASSWORD@postgres:5432/survnas"
fi

kubectl apply -f deploy/kind/metrics-server.yaml
kubectl apply -k deploy/base
kubectl -n kube-system rollout status deployment/metrics-server --timeout=5m
kubectl -n survival-nas rollout status deployment/postgres --timeout=5m
kubectl -n survival-nas rollout status deployment/s3 --timeout=5m
kubectl -n survival-nas rollout status deployment/survival-api --timeout=10m
kubectl -n survival-nas rollout status deployment/survival-inference --timeout=10m
kubectl -n survival-nas rollout status deployment/survival-reconciler --timeout=5m
kubectl -n survival-nas get pods,svc,hpa,pvc
