# Memory

This module provides multi-tier agent memory management with session state, long-term storage, and episodic memory. Supports Redis and PostgreSQL backends with in-memory fallback.

## Components

- `memory_manager.py` - Unified memory management interface

## Memory Tiers

1. **Working Memory**: Current conversation context (in-memory)
2. **Session Memory**: Cross-turn state for a session (Redis)
3. **Long-term Memory**: Persistent knowledge (PostgreSQL)
4. **Episodic Memory**: Past interaction records (PostgreSQL)

## Quick Start

```python
from capabilities.memory.memory_manager import MemoryManager

memory = MemoryManager(backend="redis")
memory.set_working("current_task", "research AI trends")
memory.save_episode("user asked about AI frameworks")
context = memory.get_relevant_context("AI frameworks")
```
