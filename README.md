# Stateful Multi-Agent IT Support System

## Overview

This project extends the HW2 RAG-enabled IT support agent into a robust, observable, and improvable agentic system with:

1. **Persistent State & Memory Management**
2. **Multi-Agent / Role-Based Architecture**
3. **Evaluation Framework**
4. **Adaptive Control (Closed-Loop Behavior)**

## Project Structure

```
HW03/
├── it_support_agent_hw3.ipynb    # Main interactive notebook
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── .env                          # API keys (OpenAI)
├── .gitignore                    # Git ignore rules
│
├── src/                          # Source code modules
│   ├── __init__.py               # Package initialization
│   ├── knowledge_base_loader.py  # IT documentation loader
│   ├── tools_and_retrieval.py    # Tool registry & vector DB
│   ├── memory_module.py          # Short-term & persistent memory
│   ├── agent_roles.py            # Multi-agent architecture
│   ├── evaluation_framework.py   # Automated metrics & testing
│   ├── adaptive_control.py       # Closed-loop control system
│   └── semantic_cache.py         # Advanced: semantic caching
│
├── outputs/                      # Generated outputs
│   ├── evaluation_report.json    # Evaluation results
│   ├── execution_trace.json      # Annotated trace
│
├── chroma_db/                    # ChromaDB vector store
├── memory_db/                    # SQLite memory database
└── cache_db/                     # Semantic cache database
```

## Features

### 1. Persistent State & Memory Management

**Implementation**: `memory_module.py`

- **Short-term Memory**: Session-level context (conversation history, tool outputs, current plan)
- **Persistent Memory**: SQLite database storing:
  - User preferences
  - Task history
  - Performance metrics
  - Interaction summaries

**Memory Policies**:
- **Write Policy**: Store after each task completion
- **Read Policy**: Consult at session start and during planning phase
- **Pruning Strategy**: Summarize entries older than 30 days, delete detailed records

### 2. Multi-Agent Architecture

**Implementation**: `agent_roles.py`

Three specialized agents with structured communication:

| Agent | Responsibility | Input | Output |
|-------|---------------|-------|--------|
| **PlannerAgent** | Analyze tickets, create execution plans | Ticket details, memory context | ExecutionPlan |
| **ExecutorAgent** | Execute plans, call tools, search KB | ExecutionPlan | ExecutionResult |
| **VerifierAgent** | Verify responses, detect hallucinations | ExecutionResult | VerificationResult |

**Communication Flow**: Planner → Executor → Verifier → (Feedback Loop)

### 3. Evaluation Framework

**Implementation**: `evaluation_framework.py`

**Quantitative Metrics**:
1. Groundedness Score (0-1)
2. Tool Selection Accuracy (F1)
3. Task Completion Rate
4. Plan Adherence Score
5. Hallucination Frequency
6. Response Quality Score (composite)

**Test Cases**: 5 pre-defined test cases covering:
- Account lockout
- VPN authentication failure
- Password reset
- Remote Desktop issues
- Undocumented issues (for escalation testing)

### 4. Adaptive Control

**Implementation**: `adaptive_control.py`

**Control Loop**: Observe -> Reason -> Decide -> Act -> Evaluate -> Update -> Repeat

**Adaptive Behaviors**:
- If groundedness < 0.5 -> Re-retrieve from KB
- If tool fails → Retry (max 2 times) or select alternative
- If hallucination detected -> Regenerate response
- If iteration limit exceeded -> Escalate to human
- If confidence low -> Request clarification

### 5. Advanced Extension: Semantic Caching (Bonus)

**Implementation**: `semantic_cache.py`

A production-ready semantic caching system that improves performance and reduces costs:

**Features**:
- **Semantic Similarity Matching**: Uses embeddings to find cached responses for similar (not just identical) queries
- **Configurable Threshold**: Adjustable similarity threshold (default: 85%)
- **TTL Support**: Time-to-live for cache entries with automatic expiration
- **Persistent Storage**: SQLite-backed cache survives restarts
- **Statistics Tracking**: Hit rate, cost savings, and performance metrics

**Benefits**:
- **Latency**: Cache hits return instantly (no LLM call)
- **Cost**: Reduces API usage for repeated similar queries
- **Scalability**: Handles high query volumes efficiently
- **Consistency**: Ensures consistent responses for similar issues

**Usage**:
```python
from semantic_cache import SemanticCache, CachedAgentWrapper

# Create cached agent
cached_agent = CachedAgentWrapper(adaptive_agent, similarity_threshold=0.85)

# Process with caching
result = cached_agent.process_with_caching(
    ticket_id="INC001",
    user_email="user@company.com",
    description="Can't login to my computer",
    category="account_management",
    priority="high"
)

# Check if from cache
if result['from_cache']:
    print(f"Cache hit! Similarity: {result['cache_info']['similarity']}")
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Configuration

Create a `.env` file with your OpenAI API key:

```env
OPENAI_API_KEY=your-api-key-here
```

## Usage

### Run the Interactive Notebook

```bash
jupyter notebook it_support_agent_hw3.ipynb
```

### Or Use Programmatically

```python
from openai import OpenAI
from knowledge_base_loader import load_knowledge_base
from tools_and_retrieval import RetrievalModule, create_tool_registry
from memory_module import MemoryManager
from agent_roles import AgentOrchestrator
from adaptive_control import AdaptiveAgentWrapper, ControlConfig

# Initialize components
client = OpenAI()
retrieval_module = RetrievalModule()
retrieval_module.ingest_documents(load_knowledge_base())
tool_registry = create_tool_registry(retrieval_module)
memory_manager = MemoryManager()

# Create orchestrator
orchestrator = AgentOrchestrator(
    client=client,
    tool_registry=tool_registry,
    retrieval_module=retrieval_module,
    memory_manager=memory_manager
)

# Create adaptive wrapper
adaptive_agent = AdaptiveAgentWrapper(orchestrator, retrieval_module)

# Process a ticket
result = adaptive_agent.process_with_adaptation(
    ticket_id="INC001",
    user_email="user@company.com",
    description="Cannot login to my account",
    category="account_management",
    priority="high"
)

print(result['final_response'])
```

## Key Improvements Over HW2

| Aspect | HW2 | HW3 |
|--------|-----|-----|
| Memory | Session-only | Persistent SQLite + Short-term |
| Architecture | Single agent | Multi-agent (Planner/Executor/Verifier) |
| Evaluation | Manual | Automated metrics framework |
| Error Handling | Basic | Adaptive control with retries |
| LLM Provider | Groq | OpenAI |

## Evaluation Results

Run the notebook to generate evaluation results. The framework produces:
- Results table with all metrics
- Pass/fail status for each test
- Failure analysis with root causes
- JSON report export

## Files Generated

When running the notebook:
- `./memory_db/agent_memory.db` - SQLite database
- `./chroma_db/` - Vector database
- `execution_trace.json` - Annotated execution trace
- `evaluation_report.json` - Full evaluation results

## Authors

Nadine Umutesi
Ajara Oyinloye Lawal

## License

This project is for educational purposes as part of CMU's Agentic AI course (Spring 2026).
