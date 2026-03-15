# CrewAI

CrewAI is a framework for orchestrating role-playing, autonomous AI agents. By fostering collaborative intelligence, CrewAI empowers agents to work together seamlessly, tackling complex tasks through structured roles and delegation.

## Key Concepts

- **Agent**: An autonomous unit with a role, goal, and backstory
- **Task**: A specific assignment with expected output
- **Crew**: A team of agents working together toward a common objective
- **Tool**: Callable utilities agents can use to complete tasks
- **Process**: Sequential or hierarchical task execution

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python starter.py
```

## Example Output

```
[Content Strategist] Researching trending topics in AI...
[SEO Researcher]     Identifying high-value keywords...
[Content Writer]     Drafting blog post...
[Editor]             Reviewing and polishing...

📄 Final Article:
# The Rise of Agentic AI: What Every Developer Needs to Know
...
```

## Crew Architecture

```
                   ┌─────────────────┐
                   │   Crew Manager  │
                   └────────┬────────┘
                            │ orchestrates
            ┌───────────────┼───────────────┐
            ▼               ▼               ▼
    ┌──────────────┐ ┌────────────┐ ┌─────────────┐
    │  Strategist  │ │ Researcher │ │   Writer    │
    │  (plans)     │ │ (searches) │ │  (creates)  │
    └──────────────┘ └────────────┘ └──────┬──────┘
                                           │
                                    ┌──────▼──────┐
                                    │   Editor    │
                                    │  (reviews)  │
                                    └─────────────┘
```

## When to Use CrewAI

✅ Content creation pipelines  
✅ Research + writing workflows  
✅ Customer service automation  
✅ Code review pipelines  
✅ Sales & marketing automation  
❌ Real-time streaming requirements  
❌ Stateful branching workflows (use LangGraph)  

## Resources

- [Official Docs](https://docs.crewai.com)
- [Examples](https://github.com/crewAIInc/crewAI-examples)
- [Tools Library](https://docs.crewai.com/concepts/tools)
