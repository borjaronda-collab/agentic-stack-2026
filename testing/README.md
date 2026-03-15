# Testing

Comprehensive testing patterns for AI agents, including unit tests, integration tests, evaluation metrics, prompt testing, and benchmarking utilities.

## Test Categories

| Category | Directory | Purpose |
|----------|-----------|---------|
| Unit Tests | [unit/](unit/) | Test individual agent components in isolation |
| Integration Tests | [integration/](integration/) | Test agent workflows end-to-end |
| Evaluation | [evaluation/](evaluation/) | Measure agent output quality |
| Prompt Testing | [prompt_testing/](prompt_testing/) | A/B test prompts |
| Benchmarking | [benchmarking/](benchmarking/) | Measure performance |

## Running Tests

```bash
# All tests
pytest testing/ -v

# Unit tests only
pytest testing/unit/ -v

# With coverage
pytest testing/ --cov=. --cov-report=html

# Integration tests (requires API key)
OPENAI_API_KEY=sk-... pytest testing/integration/ -v
```

## Quick Start

```bash
pip install -r testing/requirements.txt
pytest testing/unit/ -v --tb=short
```
