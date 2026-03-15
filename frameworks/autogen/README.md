# AutoGen

Microsoft AutoGen is a framework for building multi-agent systems where agents can converse with each other to solve complex tasks. It supports code execution, tool use, and various conversation patterns.

## Key Concepts

- **ConversableAgent**: Base agent class with conversation capabilities
- **AssistantAgent**: LLM-powered assistant agent
- **UserProxyAgent**: Human proxy that can execute code
- **GroupChat**: Multiple agents conversing in a group setting
- **GroupChatManager**: Orchestrates group conversations

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python starter.py
```

## Conversation Patterns

```
Two-Agent Chat:
  User ←→ Assistant

Group Chat:
  Manager
    ├── Planner
    ├── Engineer  
    └── Critic

Nested Chat:
  Orchestrator → Sub-Agent → Sub-Sub-Agent
```

## When to Use AutoGen

✅ Code generation and execution workflows  
✅ Debate/critique patterns (multiple agents reviewing)  
✅ Math and reasoning tasks  
✅ Software development automation  
✅ When you need agents to write and run code  
❌ Production deployments without sandboxing  
❌ Simple Q&A tasks  

## Resources

- [Official Docs](https://microsoft.github.io/autogen/)
- [AutoGen Studio](https://autogen-studio.com)
- [Examples](https://github.com/microsoft/autogen/tree/main/samples)
