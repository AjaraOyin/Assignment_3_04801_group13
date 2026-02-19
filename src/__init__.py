"""
IT Support Multi-Agent System
===================================

Source modules for the stateful multi-agent IT support system.

Modules:
- memory_module: Short-term and persistent memory management
- agent_roles: Planner, Executor, Verifier agents and orchestration
- tools_and_retrieval: Tool registry and semantic retrieval
- evaluation_framework: Metrics calculation and test execution
- adaptive_control: Closed-loop adaptive control system
- semantic_cache: Semantic caching for response optimization (bonus)
- knowledge_base_loader: IT documentation knowledge base
"""

from .memory_module import (
    ShortTermMemory,
    PersistentMemory,
    MemoryManager
)

from .agent_roles import (
    AgentRole,
    AgentMessage,
    ExecutionPlan,
    ExecutionResult,
    VerificationResult,
    BaseAgent,
    PlannerAgent,
    ExecutorAgent,
    VerifierAgent,
    AgentOrchestrator
)

from .tools_and_retrieval import (
    SemanticChunker,
    RetrievalModule,
    ToolRegistry,
    create_tool_registry
)

from .evaluation_framework import (
    TestCase,
    MetricResult,
    TestResult,
    EvaluationReport,
    MetricsCalculator,
    EvaluationFramework,
    DEFAULT_TEST_CASES
)

from .adaptive_control import (
    AdaptiveAction,
    AdaptiveState,
    AdaptiveDecision,
    ControlConfig,
    AdaptiveController,
    AdaptiveAgentWrapper
)

from .semantic_cache import (
    SemanticCache,
    CachedAgentWrapper
)

from .knowledge_base_loader import (
    IT_KNOWLEDGE_BASE,
    load_knowledge_base,
    ITKnowledgeBaseLoader
)

__all__ = [
    # Memory
    'ShortTermMemory', 'PersistentMemory', 'MemoryManager',
    # Agents
    'AgentRole', 'AgentMessage', 'ExecutionPlan', 'ExecutionResult',
    'VerificationResult', 'BaseAgent', 'PlannerAgent', 'ExecutorAgent',
    'VerifierAgent', 'AgentOrchestrator',
    # Tools
    'SemanticChunker', 'RetrievalModule', 'ToolRegistry', 'create_tool_registry',
    # Evaluation
    'TestCase', 'MetricResult', 'TestResult', 'EvaluationReport', 'MetricsCalculator',
    'EvaluationFramework', 'DEFAULT_TEST_CASES',
    # Adaptive Control
    'AdaptiveAction', 'AdaptiveState', 'AdaptiveDecision', 'ControlConfig',
    'AdaptiveController', 'AdaptiveAgentWrapper',
    # Cache
    'SemanticCache', 'CachedAgentWrapper',
    # Knowledge Base
    'IT_KNOWLEDGE_BASE', 'load_knowledge_base', 'ITKnowledgeBaseLoader',
]
