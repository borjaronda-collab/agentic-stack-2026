# Monitoring

Production observability stack for AI agent systems, including structured logging, distributed tracing, Prometheus metrics, and Grafana dashboards.

## Components

| Component | Directory | Description |
|-----------|-----------|-------------|
| Structured Logging | [logging/](logging/) | Correlation IDs, structured logs |
| Distributed Tracing | [tracing/](tracing/) | OpenTelemetry traces |
| Metrics | [metrics/](metrics/) | Prometheus + OTEL metrics |
| Alerts | [alerts/](alerts/) | Prometheus alert rules |
| Dashboards | [dashboards/](dashboards/) | Grafana dashboard templates |
| Performance | [performance/](performance/) | CPU/memory profiling |

## Quick Start (Docker)

```bash
cd deployment/docker
docker-compose up -d prometheus grafana
# Metrics: http://localhost:9090
# Dashboards: http://localhost:3000 (admin/admin)
```

## Key Metrics to Monitor

- `agent_requests_total` - Total agent requests
- `agent_request_duration_seconds` - Request latency histogram
- `agent_llm_tokens_total` - Token usage counter
- `agent_error_rate` - Error rate gauge
- `agent_active_sessions` - Currently active sessions
