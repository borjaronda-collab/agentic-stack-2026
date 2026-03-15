# Semantic Kernel

Microsoft Semantic Kernel is an enterprise-grade SDK for integrating AI models into applications. It features a plugin architecture, kernel-based orchestration, and deep integration with the Microsoft ecosystem.

## Key Concepts

- **Kernel**: The central orchestration engine
- **Plugins**: Collections of functions (skills) for the AI
- **Functions**: Native or semantic (prompt-based) capabilities
- **Memory**: Semantic memory with vector stores
- **Planners**: Automatic task planning and execution

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python starter.py
```

## Architecture

```
┌──────────────────────────────────────┐
│              Kernel                  │
│  ┌──────────┐  ┌──────────────────┐  │
│  │   LLM    │  │    AI Memory     │  │
│  │ Services │  │  (Vector Store)  │  │
│  └──────────┘  └──────────────────┘  │
│  ┌──────────────────────────────────┐ │
│  │           Plugins                │ │
│  │  WebSearch │ Math │ Email │ ...  │ │
│  └──────────────────────────────────┘ │
│  ┌──────────────────────────────────┐ │
│  │           Planners               │ │
│  │  Sequential │ Stepwise │ Auto   │ │
│  └──────────────────────────────────┘ │
└──────────────────────────────────────┘
```

## When to Use Semantic Kernel

✅ Enterprise applications on Azure  
✅ .NET / C# + Python hybrid environments  
✅ Applications requiring strict security/compliance  
✅ Teams familiar with Microsoft ecosystem  
✅ Plugin-based extensible architectures  

## Resources

- [Official Docs](https://learn.microsoft.com/en-us/semantic-kernel/)
- [GitHub](https://github.com/microsoft/semantic-kernel)
- [Plugin Gallery](https://github.com/microsoft/semantic-kernel/tree/main/python/samples)
