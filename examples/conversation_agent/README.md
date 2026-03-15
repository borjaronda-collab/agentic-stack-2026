# Conversation Agent

A PydanticAI-powered stateful conversational agent with persistent memory, user profile tracking, and type-safe structured outputs.

## Features

- 💬 Multi-turn conversation with full history
- 🧠 User profile tracking (name, interests, style preferences)
- 📊 Intent and sentiment detection
- ✅ Type-safe responses via Pydantic
- 🔄 Session persistence (in-memory, extensible to Redis)

## Quick Start

```bash
export OPENAI_API_KEY=sk-...
pip install pydantic-ai
python agent.py
```

## Using the Agent in Your Code

```python
from examples.conversation_agent.agent import ConversationalAgent
import asyncio

async def main():
    agent = ConversationalAgent(session_id="user-123")
    
    # First turn
    response = await agent.chat("Hi, I'm Alex, interested in AI!")
    print(response)
    
    # Continues with memory of previous turns
    response = await agent.chat("What did I say my name was?")
    print(response)  # Knows it's Alex
    
    # Session info
    summary = agent.get_session_summary()

asyncio.run(main())
```

## Response Structure

Each response includes:
- `message` — the actual response text
- `detected_intent` — question / request / chitchat / feedback
- `sentiment` — positive / neutral / negative
- `should_update_profile` — whether profile was updated
- `profile_updates` — detected name, interests, style preferences

## Extending with Redis Persistence

```python
import redis
import pickle

class RedisSessionStore:
    def __init__(self, redis_url: str):
        self.client = redis.from_url(redis_url)
    
    def get_or_create(self, session_id: str):
        data = self.client.get(f"session:{session_id}")
        if data:
            return pickle.loads(data)
        return ConversationState(session_id=session_id, ...)
    
    def save(self, state):
        self.client.setex(
            f"session:{state.session_id}",
            86400,  # 24h TTL
            pickle.dumps(state)
        )
```
