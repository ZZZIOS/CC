# pTNAS Survival Lean

Репозиторий содержит сервис NAS (поддомен AutoML) для анализа выживаемости на цензурированных табличных данных: запуск обучения нейросетевой архитектуры в Kubernetes Job, хранение результатов в PostgreSQL и S3, инференс через отдельный сервис.

## Постановка задачи

Требуется спроектировать и реализовать облачный сервис AutoML для анализа выживаемости на цензурированных табличных данных в K8S.

## Состав проекта

- `services/api/` — control-plane сервис `survnas-api` (FastAPI): датасеты, запуски, статусы, артефакты, логи, проксирование `/predict`; Deployment, Service, HPA, reconciler и Kubernetes-runner. Свой `Dockerfile`, `requirements.in`, `requirements.txt`; без ML-зависимостей.
- `services/inference/` — stateless inference-сервис `survnas-inference`: загружает `model.joblib` из S3/локального каталога, кэширует модели и обслуживает `/predict`. Свой `Dockerfile`, `requirements.in`, `requirements.txt`.
- `services/training/` — training-сервис `survnas-training`: entrypoint Job’а, пайплайн pTNAS-survival, работа с S3. Свой `Dockerfile`, `requirements.in`, `requirements.txt`.
- `deploy/base/` — Kubernetes-манифесты: namespace, RBAC, PostgreSQL, S3Proxy, API, inference, reconciler, HPA, ConfigMap.
- `deploy/kind/` — `metrics-server` для работы HPA в kind.
- `kind/` — конфигурация kind-кластера.
- `scripts/` — `kind_up.sh`, `kind_down.sh`, генератор тестового датасета `sample_dataset.py`, live-дашборд `live_pods.py`.
- `docs/` — схема архитектуры.

## Запуск в Kubernetes (prod-сценарий)

Требования: Docker, `kind`, `kubectl`, `openssl`.

Сборка образов сервисов и развёртывание:

```bash
bash scripts/kind_up.sh
```

Скрипт собирает три образа (`survival-nas-platform`, `survival-nas-inference`, `survival-nas-training`), создаёт кластер, секреты и применяет манифесты из `deploy/base`, включая `metrics-server` для HPA.

Для доступа к API и демонстрационному дашборду откройте два терминала.

```bash
# терминал 1: API
kubectl -n survival-nas port-forward svc/survival-api 8080:8000

# терминал 2: live-дашборд
python3 scripts/live_pods.py
```

Дашборд: [http://127.0.0.1:8090](http://127.0.0.1:8090) (показывает узлы, Pod’ы, Job’ы, статусы run’ов и holdout-метрики; Swagger доступен по [http://127.0.0.1:8080/docs](http://127.0.0.1:8080/docs)).

Удаление кластера:

```bash
bash scripts/kind_down.sh
```

## Архитектура

![Архитектура сервиса](docs/ARCHITECTURE_STAGE1_LANDSCAPE.jpg)

- **`survival-api`** (Deployment, 2 реплики, Service `ClusterIP`, HPA 2–5) — control plane без ML-зависимостей: принимает датасеты и run’ы, хранит метаданные в PostgreSQL, читает/пишет артефакты в S3, создаёт через Kubernetes API тренировочные Job’ы и читает их логи, проксирует `/predict` в inference-сервис.
- **`survival-inference`** (Deployment, 2 реплики, Service `ClusterIP`) — отдельный ML-сервис: загружает `model.joblib` из S3, кэширует модели в памяти реплик и обслуживает `POST /predict`.
- **`survival-reconciler`** (Deployment, 1 реплика) — опрашивает статусы Job’ов, обновляет состояние run’ов в PostgreSQL и проверяет маркер завершения `_SUCCESS` в S3.
- **Training Jobs** — один Job с одним training Pod на run: скачивает датасет из S3, проверяет SHA-256, обучает модель в `survival-nas-training` и загружает артефакты в S3.
- **PostgreSQL** — метаданные датасетов и run’ов; **S3 / S3Proxy** — датасеты, модели и артефакты; **Kubernetes API** — управление жизненным циклом training Job’ов; **metrics-server** — метрики для HPA в kind.

## Заключение

В результате реализована облачная микросервисная архитектура из трёх self-contained сервисов — `api`, `inference`, `training` — с раздельными образами и зависимостями. Control plane API не содержит ML-библиотек, inference вынесен в отдельный stateless-сервис, а обучение изолировано в Kubernetes Job/Pod. Метаданные и артефакты вынесены во внешние хранилища (PostgreSQL и S3), поэтому реплики API взаимозаменяемы, а состояние сохраняется при рестартах и отказе отдельных подов.

Связность обеспечивается через Kubernetes API и S3: API создаёт Job на run, training Pod скачивает датасет с проверкой SHA-256 и загружает модель и метрики обратно в S3, отдельный reconciler синхронизирует статусы и корректно обрабатывает TTL-удаление и частично загруженные артефакты, а `/predict` проксируется в масштабируемый inference-сервис. Проверен сквозной сценарий: загрузка CSV → создание run → обучение в Job → артефакты в S3 → обновление статуса → инференс.

Дальнейшее развитие связано с production-hardening архитектуры: аутентификация и TLS/Ingress, HA PostgreSQL, управляемый S3/MinIO, NetworkPolicy, алертинг и более тонкое управление ресурсами training Pod’ов.
