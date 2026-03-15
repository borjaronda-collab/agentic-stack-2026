# Deployment

Production deployment configurations for Docker, Kubernetes, and GitHub Actions CI/CD.

## Options

| Method | Directory | Use Case |
|--------|-----------|---------|
| Docker Compose | [docker/](docker/) | Local dev and single-host deployment |
| Kubernetes | [kubernetes/](kubernetes/) | Production scalable deployment |
| GitHub Actions | [github_actions/](github_actions/) | CI/CD pipeline |

## Quick Start

```bash
# Local development
cp environments/.env.example .env
cd docker && docker-compose -f docker-compose.yml -f docker-compose.dev.yml up

# Production (Kubernetes)
kubectl apply -f kubernetes/
```

## Stack Components

- **Agent Service**: FastAPI app serving the agent API
- **PostgreSQL**: Persistent storage for sessions and long-term memory
- **Redis**: Session memory and caching
- **Prometheus**: Metrics collection
- **Grafana**: Dashboards and alerting
