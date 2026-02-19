"""
Adaptive Control Module 
=================================
Implements closed-loop behavior that modifies system behavior based on feedback.

Adaptive Behaviors:
1. If groundedness < threshold , re-retrieve from KB
2. If tool fails, it retries or selects an alternative
3. If iteration limit exceeded , escalate to human
4. If plan fails , re-plan with different strategy
5. If confidence low , request clarification
6. If hallucination detected , regenerate response

The control loop follows: Observe , Reason , Decide , Act , Evaluate , Update , Repeat

Usage:
    from adaptive_control import AdaptiveController
    controller = AdaptiveController(config)
    action = controller.evaluate_and_adapt(state)
"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum


class AdaptiveAction(Enum):
    """Possible adaptive actions"""
    CONTINUE = "continue"
    RE_RETRIEVE = "re_retrieve"
    RETRY_TOOL = "retry_tool"
    ALTERNATIVE_TOOL = "alternative_tool"
    RE_PLAN = "re_plan"
    REGENERATE_RESPONSE = "regenerate_response"
    REQUEST_CLARIFICATION = "request_clarification"
    ESCALATE = "escalate"
    COMPLETE = "complete"


@dataclass
class AdaptiveState:
    """Current state for adaptive control"""
    iteration: int
    groundedness_score: float
    confidence_score: float
    hallucination_detected: bool
    tool_failures: List[Dict]
    tool_successes: List[Dict]
    kb_results_count: int
    plan_steps_completed: int
    plan_steps_total: int
    errors: List[str]
    last_action: Optional[str] = None


@dataclass
class AdaptiveDecision:
    """Decision made by adaptive controller"""
    action: AdaptiveAction
    reason: str
    parameters: Dict
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return {
            "action": self.action.value,
            "reason": self.reason,
            "parameters": self.parameters,
            "timestamp": self.timestamp
        }


@dataclass
class ControlConfig:
    """Configuration for adaptive control thresholds"""
    min_groundedness: float = 0.5
    min_confidence: float = 0.5
    max_iterations: int = 5
    max_tool_retries: int = 2
    min_kb_results: int = 1
    escalation_after_failures: int = 3
    re_retrieve_boost_k: int = 3  # How many more results to fetch on re-retrieve
    groundedness_threshold: float = 0.5  # min_groundedness (for demo use)
    max_tool_failures: int = 3  # Max tool failures before escalation
    escalation_on_no_kb: bool = True  # Whether to escalate when no KB results found


class AdaptiveController:
    """
    Adaptive Control System implementing closed-loop behavior.
    
    Control Loop:
    1. OBSERVE: Collect current state metrics
    2. REASON: Analyze metrics against thresholds
    3. DECIDE: Choose appropriate action
    4. ACT: Execute the action
    5. EVALUATE: Measure outcomes
    6. UPDATE: Adjust strategy if needed
    7. REPEAT: Continue until completion or escalation
    """
    
    def __init__(self, config: Optional[ControlConfig] = None):
        self.config = config or ControlConfig()
        self.decision_log: List[AdaptiveDecision] = []
        self.state_history: List[Dict] = []
        self.retry_counts: Dict[str, int] = {}
    
    def evaluate_and_adapt(self, state: AdaptiveState) -> AdaptiveDecision:
        """
        Main control loop entry point.
        Evaluates current state and returns appropriate action.
        
        Follows: Observe , Reason , Decide , Act
        """
        self._log_state(state)
        
        # Phase 1: OBSERVE & REASON
        observations = self._observe(state)
        
        # Phase 2: DECIDE
        decision = self._decide(state, observations)
        
        # Log the decision
        self.decision_log.append(decision)
        self._log_decision(decision)
        
        return decision
    
    def decide(self, state: AdaptiveState) -> AdaptiveDecision:
        """
        Public method to get a decision for a given state.
        This is a simplified interface that doesn't log state.
        Used for before/after comparison demonstrations.
        """
        observations = self._observe(state)
        return self._decide(state, observations)
    
    def _observe(self, state: AdaptiveState) -> Dict[str, Any]:
        """
        OBSERVE Phase: Analyze current state metrics.
        """
        # Use groundedness_threshold if explicitly set, otherwise use min_groundedness
        groundedness_threshold = self.config.groundedness_threshold if self.config.groundedness_threshold != 0.5 else self.config.min_groundedness
        
        observations = {
            "groundedness_ok": state.groundedness_score >= groundedness_threshold,
            "confidence_ok": state.confidence_score >= self.config.min_confidence,
            "has_hallucination": state.hallucination_detected,
            "within_iteration_limit": state.iteration < self.config.max_iterations,
            "has_sufficient_kb_results": state.kb_results_count >= self.config.min_kb_results,
            "no_kb_results": state.kb_results_count == 0,
            "tool_failure_rate": len(state.tool_failures) / max(len(state.tool_successes) + len(state.tool_failures), 1),
            "plan_progress": state.plan_steps_completed / max(state.plan_steps_total, 1),
            "total_failures": len(state.tool_failures) + len(state.errors),
            "should_escalate": False,
            "should_escalate_no_kb": False
        }
        
        # Check if should escalate due to no KB results (when escalation_on_no_kb is enabled)
        observations["should_escalate_no_kb"] = (
            self.config.escalation_on_no_kb and observations["no_kb_results"]
        )
        
        # Check if should escalate due to failures or iteration limit
        observations["should_escalate"] = (
            observations["total_failures"] >= self.config.escalation_after_failures or
            len(state.tool_failures) >= self.config.max_tool_failures or
            not observations["within_iteration_limit"]
        )
        
        return observations
    
    def _decide(self, state: AdaptiveState, observations: Dict) -> AdaptiveDecision:
        """
        DECIDE Phase: Choose action based on observations.
        Priority order of decisions.
        """
        # Priority 1: Check iteration limit
        if not observations["within_iteration_limit"]:
            return AdaptiveDecision(
                action=AdaptiveAction.ESCALATE,
                reason=f"Maximum iterations ({self.config.max_iterations}) exceeded",
                parameters={"iteration": state.iteration}
            )
        
        # Priority 2: Check for escalation due to no KB results (when enabled)
        if observations.get("should_escalate_no_kb", False):
            return AdaptiveDecision(
                action=AdaptiveAction.ESCALATE,
                reason="No KB documentation found for this issue - escalating to human",
                parameters={"kb_results_count": state.kb_results_count}
            )
        
        # Priority 3: Check for too many failures
        if observations["should_escalate"]:
            return AdaptiveDecision(
                action=AdaptiveAction.ESCALATE,
                reason=f"Too many failures ({observations['total_failures']})",
                parameters={"failures": observations["total_failures"]}
            )
        
        # Priority 4: Handle hallucination
        if observations["has_hallucination"]:
            return AdaptiveDecision(
                action=AdaptiveAction.REGENERATE_RESPONSE,
                reason="Hallucination detected in response",
                parameters={"requery_kb": True}
            )
        
        # Priority 5: Handle low groundedness
        if not observations["groundedness_ok"]:
            if not observations["has_sufficient_kb_results"]:
                return AdaptiveDecision(
                    action=AdaptiveAction.RE_RETRIEVE,
                    reason=f"Low groundedness ({state.groundedness_score:.2f}) and insufficient KB results",
                    parameters={
                        "increase_k": self.config.re_retrieve_boost_k,
                        "current_score": state.groundedness_score
                    }
                )
            else:
                return AdaptiveDecision(
                    action=AdaptiveAction.REGENERATE_RESPONSE,
                    reason=f"Low groundedness ({state.groundedness_score:.2f}) despite sufficient sources",
                    parameters={"current_score": state.groundedness_score}
                )
        
        # Priority 6: Handle tool failures
        if state.tool_failures:
            last_failure = state.tool_failures[-1]
            tool_name = last_failure.get("tool", "unknown")
            retry_count = self.retry_counts.get(tool_name, 0)
            
            if retry_count < self.config.max_tool_retries:
                self.retry_counts[tool_name] = retry_count + 1
                return AdaptiveDecision(
                    action=AdaptiveAction.RETRY_TOOL,
                    reason=f"Tool {tool_name} failed, retry attempt {retry_count + 1}",
                    parameters={
                        "tool": tool_name,
                        "retry_count": retry_count + 1,
                        "error": last_failure.get("error", "Unknown error")
                    }
                )
            else:
                return AdaptiveDecision(
                    action=AdaptiveAction.ALTERNATIVE_TOOL,
                    reason=f"Tool {tool_name} failed {retry_count} times, finding alternative",
                    parameters={"failed_tool": tool_name}
                )
        
        # Priority 6: Handle low confidence
        if not observations["confidence_ok"]:
            return AdaptiveDecision(
                action=AdaptiveAction.REQUEST_CLARIFICATION,
                reason=f"Low confidence ({state.confidence_score:.2f})",
                parameters={
                    "current_confidence": state.confidence_score,
                    "threshold": self.config.min_confidence
                }
            )
        
        # Priority 7: Check plan progress
        if observations["plan_progress"] < 0.5 and state.iteration > 2:
            return AdaptiveDecision(
                action=AdaptiveAction.RE_PLAN,
                reason=f"Low plan progress ({observations['plan_progress']:.0%}) after {state.iteration} iterations",
                parameters={"plan_progress": observations["plan_progress"]}
            )
        
        # Priority 8: All checks passed
        if observations["groundedness_ok"] and observations["confidence_ok"]:
            return AdaptiveDecision(
                action=AdaptiveAction.COMPLETE,
                reason="All quality thresholds met",
                parameters={
                    "groundedness": state.groundedness_score,
                    "confidence": state.confidence_score
                }
            )
        
        # Default: Continue execution
        return AdaptiveDecision(
            action=AdaptiveAction.CONTINUE,
            reason="Continuing normal execution",
            parameters={}
        )
    
    def _log_state(self, state: AdaptiveState):
        """Log state for debugging and tracing"""
        self.state_history.append({
            "iteration": state.iteration,
            "groundedness": state.groundedness_score,
            "confidence": state.confidence_score,
            "hallucination": state.hallucination_detected,
            "tool_failures": len(state.tool_failures),
            "tool_successes": len(state.tool_successes),
            "kb_results": state.kb_results_count,
            "plan_progress": f"{state.plan_steps_completed}/{state.plan_steps_total}",
            "timestamp": datetime.now().isoformat()
        })
    
    def _log_decision(self, decision: AdaptiveDecision):
        """Log decision for tracing"""
        print(f"[ADAPTIVE CONTROL] Decision: {decision.action.value}")
        print(f"  Reason: {decision.reason}")
        if decision.parameters:
            print(f"  Parameters: {json.dumps(decision.parameters, indent=2)}")
    
    def get_control_trace(self) -> List[Dict]:
        """Get the complete control loop trace"""
        trace = []
        
        for i, (state, decision) in enumerate(zip(self.state_history, self.decision_log)):
            trace.append({
                "iteration": i + 1,
                "phase": "OBSERVE",
                "state": state
            })
            trace.append({
                "iteration": i + 1,
                "phase": "DECIDE",
                "decision": decision.to_dict()
            })
        
        return trace
    
    def reset(self):
        """Reset controller state for new task"""
        self.decision_log = []
        self.state_history = []
        self.retry_counts = {}


class AdaptiveAgentWrapper:
    """
    Wraps an agent with adaptive control capabilities.
    Implements the full Observe , Reason , Decide , Act , Evaluate , Update loop.
    """
    
    def __init__(self, orchestrator, retrieval_module, config: Optional[ControlConfig] = None):
        self.orchestrator = orchestrator
        self.retrieval = retrieval_module
        self.controller = AdaptiveController(config)
        self.execution_trace: List[Dict] = []
    
    def process_with_adaptation(
        self,
        ticket_id: str,
        user_email: str,
        description: str,
        category: str,
        priority: str
    ) -> Dict:
        """
        Process a ticket with adaptive control.
        Will retry, re-retrieve, or escalate based on feedback.
        """
        self.controller.reset()
        self.execution_trace = []
        
        iteration = 0
        max_adaptation_iterations = 3
        current_result = None
        
        while iteration < max_adaptation_iterations:
            iteration += 1
            self._log_trace("ITERATION_START", {"iteration": iteration})
            
            # ========== ACT Phase ==========
            print(f"\n[Adaptive Iteration {iteration}]")
            self._log_trace("ACT", {"action": "process_ticket"})
            
            result = self.orchestrator.process_ticket(
                ticket_id=ticket_id,
                user_email=user_email,
                description=description,
                category=category,
                priority=priority
            )
            current_result = result
            
            # ========== EVALUATE Phase ==========
            self._log_trace("EVALUATE", {"metrics": result.get("metrics", {})})
            
            # Build state from result
            state = self._build_state(result, iteration)
            
            # ========== DECIDE Phase (via controller) ==========
            decision = self.controller.evaluate_and_adapt(state)
            self._log_trace("DECIDE", decision.to_dict())
            
            # ========== HANDLE Decision ==========
            if decision.action == AdaptiveAction.COMPLETE:
                self._log_trace("COMPLETE", {"reason": decision.reason})
                break
            
            elif decision.action == AdaptiveAction.ESCALATE:
                self._log_trace("ESCALATE", {"reason": decision.reason})
                result["escalated"] = True
                result["escalation_reason"] = decision.reason
                break
            
            elif decision.action == AdaptiveAction.RE_RETRIEVE:
                # ========== UPDATE Phase: Re-retrieve with more results ==========
                self._log_trace("UPDATE", {"action": "re_retrieve"})
                new_k = self.controller.config.re_retrieve_boost_k + 5
                self.orchestrator.executor.retrieval = self.retrieval
                print(f"  Re-retrieving with k={new_k}")
            
            elif decision.action == AdaptiveAction.REGENERATE_RESPONSE:
                self._log_trace("UPDATE", {"action": "regenerate_response"})
                print("  Regenerating response...")
            
            elif decision.action == AdaptiveAction.REQUEST_CLARIFICATION:
                result["needs_clarification"] = True
                result["clarification_reason"] = decision.reason
                self._log_trace("UPDATE", {"action": "request_clarification"})
                break
            
            else:
                # Continue or other actions
                self._log_trace("UPDATE", {"action": decision.action.value})
        
        # Add adaptation trace to result
        result["adaptive_control"] = {
            "iterations": iteration,
            "control_trace": self.controller.get_control_trace(),
            "execution_trace": self.execution_trace,
            "final_decision": self.controller.decision_log[-1].to_dict() if self.controller.decision_log else None
        }
        
        return result
    
    def _build_state(self, result: Dict, iteration: int) -> AdaptiveState:
        """Build adaptive state from agent result"""
        metrics = result.get("metrics", {})
        execution = result.get("execution", {})
        plan = result.get("plan", {})
        
        # Separate tool successes and failures
        tools_used = execution.get("tools_used", [])
        tool_failures = [t for t in tools_used if not t.get("success", False)]
        tool_successes = [t for t in tools_used if t.get("success", False)]
        
        return AdaptiveState(
            iteration=iteration,
            groundedness_score=metrics.get("groundedness_score", 0.0),
            confidence_score=metrics.get("plan_confidence", 0.5),
            hallucination_detected=metrics.get("hallucination_detected", False),
            tool_failures=tool_failures,
            tool_successes=tool_successes,
            kb_results_count=len(execution.get("kb_articles_retrieved", [])),
            plan_steps_completed=len([s for s in execution.get("steps_completed", []) if s.get("status") == "completed"]),
            plan_steps_total=len(plan.get("steps", [])),
            errors=execution.get("errors", [])
        )
    
    def _log_trace(self, phase: str, data: Dict):
        """Log execution trace entry"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "phase": phase,
            "data": data
        }
        self.execution_trace.append(entry)
        print(f"  [TRACE] {phase}: {json.dumps(data)[:100]}...")
    
    def get_execution_trace(self) -> List[Dict]:
        """Get full execution trace"""
        return self.execution_trace


if __name__ == "__main__":
    print("Adaptive Control module loaded successfully!")
    print("Available classes: AdaptiveController, AdaptiveAgentWrapper")
    print("\nAdaptive Actions:")
    for action in AdaptiveAction:
        print(f"  - {action.value}")
