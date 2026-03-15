# PydanticAI

PydanticAI is a Python AI agent framework built on Pydantic, designed for type-safe structured outputs, dependency injection, and production-grade validation. It brings the reliability of Pydantic's data validation to AI agent interactions.

## Key Concepts

- **Agent**: Typed agent with generic output type parameter
- **RunContext**: Dependency injection for agent tools
- **Structured Output**: Automatic Pydantic model validation
- **Result Validators**: Post-generation validation hooks
- **System Prompts**: Dynamic system prompt generation

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python starter.py
```

## Type-Safe Pattern

```python
class AnalysisResult(BaseModel):
    summary: str
    confidence: float
    topics: list[str]
    recommendations: list[str]

agent: Agent[None, AnalysisResult] = Agent(
    model="openai:gpt-4o-mini",
    result_type=AnalysisResult,
)

result = await agent.run("Analyze AI trends")
# result.data is AnalysisResult - fully typed!
print(result.data.confidence)  # float, guaranteed
```

## When to Use PydanticAI

✅ Applications requiring strict structured outputs  
✅ Data pipelines with validation requirements  
✅ Type-safety critical production systems  
✅ When you use Pydantic throughout your stack  
✅ Testing-heavy projects (great testability)  
❌ Complex multi-agent orchestration  
❌ Highly conversational agents  

## Resources

- [Official Docs](https://ai.pydantic.dev)
- [GitHub](https://github.com/pydantic/pydantic-ai)
- [Examples](https://ai.pydantic.dev/examples/)
