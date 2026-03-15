# Advanced Patterns

This directory contains advanced patterns for production AI agent systems, covering SQL optimization, distributed observability, load testing, and cost analysis.

## Contents

| Module | Description |
|--------|-------------|
| [`sql_optimization/`](sql_optimization/) | SQL query generation, optimization, and caching |
| [`observability/`](observability/) | Distributed tracing with correlation IDs |
| [`benchmarking/`](benchmarking/) | Load testing and latency analysis |
| [`cost_analysis/`](cost_analysis/) | Token counting and API cost tracking |

## Quick Start

```bash
pip install -r requirements.txt
```

### SQL Optimization

```python
from advanced.sql_optimization.query_optimizer import QueryOptimizer
from advanced.sql_optimization.query_cache import QueryCache

cache = QueryCache(backend="redis", ttl=300)
optimizer = QueryOptimizer(cache=cache)

result = await optimizer.execute(
    "Find all users who signed up in the last 30 days",
    schema=my_schema
)
```

### Cost Tracking

```python
from advanced.cost_analysis.cost_tracker import CostTracker
from advanced.cost_analysis.token_counter import TokenCounter

tracker = CostTracker()
counter = TokenCounter(provider="openai")

tokens = counter.count("gpt-4o", prompt, response)
tracker.record(model="gpt-4o", tokens=tokens)
print(tracker.summary())
```

### Load Testing

```python
from advanced.benchmarking.load_tester import LoadTester

tester = LoadTester(target_url="http://localhost:8000/agent")
results = await tester.run(
    concurrent_users=50,
    requests_per_user=10,
    payload={"query": "Hello agent"}
)
tester.print_report(results)
```

## Requirements

See [`requirements.txt`](requirements.txt) for dependencies.
