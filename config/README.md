# Configuration

Shared configuration and schema definitions for the Agentic Stack.

## Files

- `settings.py` - Pydantic Settings class with all environment variables
- `schemas.py` - Pydantic schemas for agents, tools, and messages
- `constants.py` - Application-wide constants
- `utils.py` - Utility functions (retry, rate limiting, etc.)

## Usage

```python
from config.settings import get_settings

settings = get_settings()
print(settings.openai_api_key)
print(settings.redis_url)
```
