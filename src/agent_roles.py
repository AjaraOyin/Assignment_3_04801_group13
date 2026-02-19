"""
Multi-Agent / Role-Based Architecture
================================================
Implements structured role separation with distinct agents:
1. PlannerAgent - Analyzes tickets and creates execution plans
2. ExecutorAgent - Executes plans using tools
3. VerifierAgent - Verifies responses and checks for hallucinations

Each agent has:
- Clearly defined responsibility
- Structured input/output
- Communication protocol

Usage:
    from agent_roles import PlannerAgent, ExecutorAgent, VerifierAgent, AgentOrchestrator
"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from enum import Enum
from openai import OpenAI


class AgentRole(Enum):
    """Enum for agent roles"""
    PLANNER = "planner"
    EXECUTOR = "executor"
    VERIFIER = "verifier"


@dataclass
class AgentMessage:
    """Structured message for inter-agent communication"""
    sender: AgentRole
    receiver: AgentRole
    message_type: str  # plan, execution_result, verification_result, feedback
    content: Dict
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return {
            "sender": self.sender.value,
            "receiver": self.receiver.value,
            "message_type": self.message_type,
            "content": self.content,
            "timestamp": self.timestamp
        }


@dataclass
class ExecutionPlan:
    """Structured execution plan from Planner"""
    plan_id: str
    task_summary: str
    steps: List[Dict]  # [{step_id, action, tool, parameters, expected_outcome}]
    fallback_strategy: str
    estimated_confidence: float
    requires_kb_search: bool
    requires_tool_calls: bool
    escalation_conditions: List[str]


@dataclass
class ExecutionResult:
    """Structured result from Executor"""
    plan_id: str
    steps_completed: List[Dict]
    tools_used: List[Dict]
    kb_articles_retrieved: List[str]
    response_draft: str
    success: bool
    errors: List[str]


@dataclass 
class VerificationResult:
    """Structured result from Verifier"""
    plan_id: str
    groundedness_score: float
    hallucination_detected: bool
    hallucination_details: Optional[str]
    unsupported_claims: List[str]
    suggested_corrections: List[str]
    final_response: str
    verification_passed: bool


class BaseAgent:
    """Base class for all agents"""
    
    def __init__(self, client: OpenAI, role: AgentRole, model: str = "gpt-4o-mini"):
        self.client = client
        self.role = role
        self.model = model
        self.message_log: List[AgentMessage] = []
    
    def _call_llm(self, system_prompt: str, user_prompt: str, 
                  tools: List[Dict] = None, temperature: float = 0.1) -> str:
        """Call LLM with given prompts"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature
        }
        
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message
    
    def log_message(self, message: AgentMessage):
        """Log a message"""
        self.message_log.append(message)
    
    def get_message_log(self) -> List[Dict]:
        """Get all logged messages"""
        return [m.to_dict() for m in self.message_log]


class PlannerAgent(BaseAgent):
    """
    Planning Agent - Responsible for:
    1. Analyzing incoming tickets/requests
    2. Creating structured execution plans
    3. Determining which tools and KB searches are needed
    4. Defining success criteria and fallback strategies
    """
    
    SYSTEM_PROMPT = """You are a Planning Agent for an IT Support system. Your role is to analyze incoming support tickets and create detailed execution plans.

Your responsibilities:
1. Understand the user's issue from the ticket description
2. Determine what information needs to be gathered (KB search, user status check, etc.)
3. Create a step-by-step plan for the Executor agent
4. Define clear success criteria
5. Identify conditions that would require escalation

Output Format:
You must respond with a valid JSON object containing:
{
    "task_summary": "Brief summary of the issue",
    "steps": [
        {
            "step_id": 1,
            "action": "Description of what to do",
            "tool": "tool_name or null",
            "parameters": {},
            "expected_outcome": "What we expect to achieve"
        }
    ],
    "fallback_strategy": "What to do if primary approach fails",
    "estimated_confidence": 0.0-1.0,
    "requires_kb_search": true/false,
    "requires_tool_calls": true/false,
    "escalation_conditions": ["condition1", "condition2"]
}

Important Guidelines:
- Always start with a KB search if the issue type is unclear
- For account issues, always verify user status first
- Include verification steps in the plan
- Set realistic confidence estimates
- Define clear escalation triggers"""
    
    def __init__(self, client: OpenAI, model: str = "gpt-4o-mini"):
        super().__init__(client, AgentRole.PLANNER, model)
    
    def create_plan(
        self, 
        ticket_id: str,
        user_email: str,
        description: str,
        category: str,
        priority: str,
        past_solutions: List[Dict] = None,
        user_history: Dict = None
    ) -> Tuple[ExecutionPlan, AgentMessage]:
        """
        Create an execution plan for the given ticket.
        
        Args:
            ticket_id: Ticket identifier
            user_email: User's email
            description: Issue description
            category: Issue category
            priority: Ticket priority
            past_solutions: Similar past solutions from memory
            user_history: User's interaction history
        
        Returns:
            ExecutionPlan and AgentMessage to send to Executor
        """
        # Build context from memory
        context_info = ""
        if past_solutions:
            context_info += "\n\nSimilar past issues and solutions:\n"
            for sol in past_solutions[:3]:
                context_info += f"- {sol.get('query', 'N/A')}: {sol.get('response', 'N/A')[:200]}...\n"
        
        if user_history:
            context_info += f"\n\nUser interaction history:\n"
            context_info += f"- Total past tasks: {user_history.get('recent_tasks', 0)}\n"
            context_info += f"- Average resolution confidence: {user_history.get('avg_confidence', 0):.2f}\n"
        
        user_prompt = f"""Create an execution plan for this IT support ticket:

Ticket ID: {ticket_id}
User: {user_email}
Category: {category}
Priority: {priority}
Description: {description}
{context_info}

Available tools (use EXACT parameter names shown):

1. knowledge_base_search_tool - Search IT documentation
   Parameters: {{
     "query": "search query text" (required),
     "category": "account_management|network|remote_desktop|software|active_directory" (optional),
     "limit": integer (optional, default 5)
   }}

2. active_directory_tool - Check/modify user accounts
   Parameters: {{
     "action": "get_user_status|reset_password|unlock_account|get_group_membership" (required),
     "user_identifier": "user email address" (required) - USE THIS EXACT NAME,
     "new_password": "string" (optional, only for reset_password)
   }}

3. servicenow_ticket_tool - Manage tickets
   Parameters: {{
     "action": "get_ticket|update_ticket|add_comment|change_status" (required),
     "ticket_id": "ticket number like INC0012345" (required for most actions),
     "update_fields": {{"status": "new|in_progress|pending|resolved|closed", ...}} (for update/change_status),
     "comment_text": "comment string" (for add_comment)
   }}

IMPORTANT: Use the EXACT parameter names as shown above. For example, use "user_identifier" (not "user_email") for the active_directory_tool.

Create a detailed plan to resolve this issue. Respond ONLY with JSON, no other text."""

        response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
        
        try:
            # Parse the JSON response
            content = response.content
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            plan_data = json.loads(content.strip())
            
            plan = ExecutionPlan(
                plan_id=f"PLAN-{ticket_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                task_summary=plan_data.get("task_summary", ""),
                steps=plan_data.get("steps", []),
                fallback_strategy=plan_data.get("fallback_strategy", "Escalate to human"),
                estimated_confidence=plan_data.get("estimated_confidence", 0.5),
                requires_kb_search=plan_data.get("requires_kb_search", True),
                requires_tool_calls=plan_data.get("requires_tool_calls", True),
                escalation_conditions=plan_data.get("escalation_conditions", [])
            )
            
        except (json.JSONDecodeError, KeyError) as e:
            # Fallback plan if parsing fails
            plan = ExecutionPlan(
                plan_id=f"PLAN-{ticket_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                task_summary=f"Resolve: {description[:100]}",
                steps=[
                    {"step_id": 1, "action": "Search KB for relevant documentation", 
                     "tool": "knowledge_base_search_tool", "parameters": {"query": description[:100]},
                     "expected_outcome": "Find relevant troubleshooting steps"},
                    {"step_id": 2, "action": "Check user account status", 
                     "tool": "active_directory_tool", "parameters": {"action": "get_user_status", "user_identifier": user_email},
                     "expected_outcome": "Determine if account has issues"},
                    {"step_id": 3, "action": "Take corrective action based on findings", 
                     "tool": None, "parameters": {},
                     "expected_outcome": "Resolve the issue"}
                ],
                fallback_strategy="Escalate to human technician",
                estimated_confidence=0.5,
                requires_kb_search=True,
                requires_tool_calls=True,
                escalation_conditions=["No KB documentation found", "Tool execution fails"]
            )
        
        # Create message for Executor
        message = AgentMessage(
            sender=AgentRole.PLANNER,
            receiver=AgentRole.EXECUTOR,
            message_type="plan",
            content=asdict(plan)
        )
        self.log_message(message)
        
        return plan, message


class ExecutorAgent(BaseAgent):
    """
    Executor Agent - Responsible for:
    1. Executing the plan created by Planner
    2. Making tool calls
    3. Performing KB searches
    4. Generating response drafts
    """
    
    SYSTEM_PROMPT = """You are an Executor Agent for an IT Support system. Your role is to execute the plan provided by the Planner agent.

Your responsibilities:
1. Execute each step in the plan sequentially
2. Use the appropriate tools when needed
3. Gather information from the knowledge base
4. Generate a comprehensive response based on gathered information
5. Report any errors or issues encountered

When generating the final response:
- Base your response ONLY on information from KB articles and tool results
- Cite sources when providing troubleshooting steps
- Be specific about actions taken
- If you cannot find relevant information, acknowledge this clearly

Do NOT invent procedures or make up information not found in the KB or tool outputs."""
    
    def __init__(self, client: OpenAI, tool_registry, retrieval_module, model: str = "gpt-4o-mini"):
        super().__init__(client, AgentRole.EXECUTOR, model)
        self.tool_registry = tool_registry
        self.retrieval = retrieval_module
        
        # Parameter normalization mappings for common LLM mistakes
        self._param_mappings = {
            "active_directory_tool": {
                "user_email": "user_identifier",
                "email": "user_identifier",
                "user": "user_identifier",
                "username": "user_identifier",
            },
            "servicenow_ticket_tool": {
                "comment": "comment_text",
                "text": "comment_text",
                "note": "comment_text",
                "notes": "comment_text",
                "fields": "update_fields",
            }
        }
    
    def _normalize_parameters(self, tool_name: str, params: Dict) -> Dict:
        """Normalize parameter names to match tool expectations."""
        if tool_name not in self._param_mappings:
            return params
        
        normalized = {}
        mappings = self._param_mappings[tool_name]
        
        for key, value in params.items():
            if key in mappings:
                normalized[mappings[key]] = value
            else:
                normalized[key] = value
        
        return normalized
    
    def execute_plan(
        self, 
        plan: ExecutionPlan,
        ticket_context: Dict
    ) -> Tuple[ExecutionResult, AgentMessage]:
        """
        Execute the given plan.
        
        Args:
            plan: ExecutionPlan from Planner
            ticket_context: Additional context about the ticket
        
        Returns:
            ExecutionResult and AgentMessage to send to Verifier
        """
        steps_completed = []
        tools_used = []
        kb_articles = []
        errors = []
        
        # Execute each step
        for step in plan.steps:
            step_result = {"step_id": step.get("step_id"), "status": "pending"}
            
            tool_name = step.get("tool")
            
            if tool_name == "knowledge_base_search_tool":
                # Execute KB search
                try:
                    query = step.get("parameters", {}).get("query", plan.task_summary)
                    results = self.retrieval.search(query, top_k=5)
                    
                    for r in results:
                        kb_articles.append({
                            "title": r["metadata"].get("title", "Unknown"),
                            "category": r["metadata"].get("category", "general"),
                            "content": r["content"],
                            "score": r["score"]
                        })
                    
                    step_result["status"] = "completed"
                    step_result["result"] = f"Found {len(results)} relevant articles"
                    tools_used.append({
                        "tool": tool_name,
                        "parameters": step.get("parameters", {}),
                        "success": True,
                        "result_count": len(results)
                    })
                except Exception as e:
                    step_result["status"] = "failed"
                    step_result["error"] = str(e)
                    errors.append(f"KB search failed: {str(e)}")
            
            elif tool_name and tool_name in self.tool_registry.tools:
                # Execute tool
                try:
                    params = step.get("parameters", {})
                    # Normalize parameter names to handle common LLM mistakes
                    params = self._normalize_parameters(tool_name, params)
                    result = self.tool_registry.execute(tool_name, params)
                    
                    step_result["status"] = "completed" if result.get("success") else "failed"
                    step_result["result"] = result
                    tools_used.append({
                        "tool": tool_name,
                        "parameters": params,
                        "success": result.get("success", False),
                        "result": result
                    })
                    
                    if not result.get("success"):
                        errors.append(f"Tool {tool_name} failed: {result.get('error', 'Unknown error')}")
                except Exception as e:
                    step_result["status"] = "failed"
                    step_result["error"] = str(e)
                    errors.append(f"Tool {tool_name} exception: {str(e)}")
            
            else:
                # Non-tool step (reasoning/analysis)
                step_result["status"] = "completed"
                step_result["result"] = "Analysis step completed"
            
            steps_completed.append(step_result)
        
        # Generate response draft based on gathered information
        response_draft = self._generate_response_draft(
            plan, kb_articles, tools_used, ticket_context
        )
        
        result = ExecutionResult(
            plan_id=plan.plan_id,
            steps_completed=steps_completed,
            tools_used=tools_used,
            kb_articles_retrieved=[a["content"][:500] for a in kb_articles],
            response_draft=response_draft,
            success=len(errors) == 0,
            errors=errors
        )
        
        # Create message for Verifier
        message = AgentMessage(
            sender=AgentRole.EXECUTOR,
            receiver=AgentRole.VERIFIER,
            message_type="execution_result",
            content=asdict(result)
        )
        self.log_message(message)
        
        return result, message
    
    def _generate_response_draft(
        self, 
        plan: ExecutionPlan, 
        kb_articles: List[Dict],
        tools_used: List[Dict],
        ticket_context: Dict
    ) -> str:
        """Generate a response draft based on execution results"""
        
        # Build context for LLM
        kb_context = "\n\n".join([
            f"KB Article: {a['title']}\n{a['content'][:1000]}"
            for a in kb_articles[:3]
        ]) if kb_articles else "No relevant KB articles found."
        
        tool_context = "\n".join([
            f"Tool: {t['tool']}, Success: {t['success']}, Result: {json.dumps(t.get('result', {}))[:300]}"
            for t in tools_used
        ]) if tools_used else "No tools were executed."
        
        user_prompt = f"""Based on the following information, generate a helpful response to the user's IT support ticket.

Ticket Information:
- User: {ticket_context.get('user_email', 'Unknown')}
- Issue: {ticket_context.get('description', 'No description')}
- Category: {ticket_context.get('category', 'general')}

Knowledge Base Information:
{kb_context}

Tool Execution Results:
{tool_context}

Plan Summary:
{plan.task_summary}

Instructions:
1. Provide a clear explanation of the issue (if identified)
2. List the actions taken to resolve it
3. Include relevant troubleshooting steps from KB articles
4. Be specific about what was done and the outcome
5. If the issue couldn't be fully resolved, explain why and suggest next steps
6. Do NOT invent information not found in the KB or tool results

Generate a professional, helpful response:"""

        response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
        return response.content


class VerifierAgent(BaseAgent):
    """
    Verifier Agent - Responsible for:
    1. Checking response groundedness against sources
    2. Detecting hallucinations
    3. Suggesting corrections
    4. Final quality assurance
    """
    
    SYSTEM_PROMPT = """You are a Verifier Agent for an IT Support system. Your role is to verify the quality and accuracy of responses before they are sent to users.

Your responsibilities:
1. Check if the response is grounded in the provided KB articles and tool outputs
2. Detect any hallucinated or fabricated information
3. Identify unsupported claims
4. Suggest corrections if needed
5. Calculate a groundedness score

Groundedness Score Guidelines:
- 1.0: All claims fully supported by sources
- 0.7-0.9: Most claims supported, minor unsupported details
- 0.5-0.7: Some claims supported, some unsupported
- 0.3-0.5: Many unsupported claims
- 0.0-0.3: Mostly fabricated or unsupported

You must respond with valid JSON only."""
    
    def __init__(self, client: OpenAI, model: str = "gpt-4o-mini"):
        super().__init__(client, AgentRole.VERIFIER, model)
    
    def verify_response(
        self,
        execution_result: ExecutionResult,
        ticket_context: Dict
    ) -> Tuple[VerificationResult, AgentMessage]:
        """
        Verify the response from Executor.
        
        Args:
            execution_result: Result from Executor agent
            ticket_context: Original ticket context
        
        Returns:
            VerificationResult and AgentMessage with feedback
        """
        # Build verification prompt
        sources_text = "\n".join([
            f"Source {i+1}: {article[:500]}..."
            for i, article in enumerate(execution_result.kb_articles_retrieved)
        ]) if execution_result.kb_articles_retrieved else "No KB sources available."
        
        tool_results_text = "\n".join([
            f"Tool Result {i+1}: {json.dumps(tool)[:300]}"
            for i, tool in enumerate(execution_result.tools_used)
        ]) if execution_result.tools_used else "No tool results available."
        
        user_prompt = f"""Verify this IT support response for accuracy and groundedness.

RESPONSE TO VERIFY:
{execution_result.response_draft}

KB SOURCES:
{sources_text}

TOOL RESULTS:
{tool_results_text}

Original Issue: {ticket_context.get('description', 'Unknown')}

Analyze the response and provide:
1. A groundedness score (0.0-1.0)
2. Whether hallucination is detected (true/false)
3. List of unsupported claims
4. Suggested corrections (if any)
5. Final approved response (corrected if needed)

Respond with JSON only:
{{
    "groundedness_score": 0.0-1.0,
    "hallucination_detected": true/false,
    "hallucination_details": "explanation or null",
    "unsupported_claims": ["claim1", "claim2"],
    "suggested_corrections": ["correction1"],
    "final_response": "The corrected or approved response",
    "verification_passed": true/false
}}"""

        response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
        
        try:
            content = response.content
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            verification_data = json.loads(content.strip())
            
            result = VerificationResult(
                plan_id=execution_result.plan_id,
                groundedness_score=verification_data.get("groundedness_score", 0.5),
                hallucination_detected=verification_data.get("hallucination_detected", False),
                hallucination_details=verification_data.get("hallucination_details"),
                unsupported_claims=verification_data.get("unsupported_claims", []),
                suggested_corrections=verification_data.get("suggested_corrections", []),
                final_response=verification_data.get("final_response", execution_result.response_draft),
                verification_passed=verification_data.get("verification_passed", True)
            )
            
        except (json.JSONDecodeError, KeyError) as e:
            # Fallback if parsing fails
            result = VerificationResult(
                plan_id=execution_result.plan_id,
                groundedness_score=0.5,
                hallucination_detected=False,
                hallucination_details="Verification parsing failed",
                unsupported_claims=[],
                suggested_corrections=[],
                final_response=execution_result.response_draft,
                verification_passed=True
            )
        
        # Create feedback message
        message = AgentMessage(
            sender=AgentRole.VERIFIER,
            receiver=AgentRole.PLANNER,  # Feedback goes to Planner for learning
            message_type="verification_result",
            content=asdict(result)
        )
        self.log_message(message)
        
        return result, message


class AgentOrchestrator:
    """
    Orchestrates communication between agents.
    Implements the full planning → execution → verification flow.
    """
    
    def __init__(
        self, 
        client: OpenAI, 
        tool_registry, 
        retrieval_module,
        memory_manager=None,
        model: str = "gpt-4o-mini"
    ):
        self.planner = PlannerAgent(client, model)
        self.executor = ExecutorAgent(client, tool_registry, retrieval_module, model)
        self.verifier = VerifierAgent(client, model)
        self.memory = memory_manager
        self.communication_log: List[AgentMessage] = []
    
    def process_ticket(
        self,
        ticket_id: str,
        user_email: str,
        description: str,
        category: str,
        priority: str
    ) -> Dict:
        """
        Process a ticket through the multi-agent pipeline.
        
        Flow: Planner → Executor → Verifier → (Feedback Loop if needed)
        """
        print(f"\n{'='*60}")
        print(f"MULTI-AGENT PROCESSING: {ticket_id}")
        print(f"{'='*60}")
        
        ticket_context = {
            "ticket_id": ticket_id,
            "user_email": user_email,
            "description": description,
            "category": category,
            "priority": priority
        }
        
        # Get context from memory if available
        past_solutions = []
        user_history = None
        if self.memory:
            past_solutions = self.memory.get_similar_past_solutions(category)
            user_history = self.memory.persistent.get_user_summary(user_email)
        
        # ========== PLANNING PHASE ==========
        print("\n[PHASE 1: PLANNING]")
        plan, plan_message = self.planner.create_plan(
            ticket_id=ticket_id,
            user_email=user_email,
            description=description,
            category=category,
            priority=priority,
            past_solutions=past_solutions,
            user_history=user_history
        )
        self.communication_log.append(plan_message)
        print(f"Plan created: {plan.plan_id}")
        print(f"Steps: {len(plan.steps)}")
        print(f"Estimated confidence: {plan.estimated_confidence}")
        
        # ========== EXECUTION PHASE ==========
        print("\n[PHASE 2: EXECUTION]")
        execution_result, exec_message = self.executor.execute_plan(plan, ticket_context)
        self.communication_log.append(exec_message)
        print(f"Steps completed: {len(execution_result.steps_completed)}")
        print(f"Tools used: {len(execution_result.tools_used)}")
        print(f"KB articles retrieved: {len(execution_result.kb_articles_retrieved)}")
        
        # ========== VERIFICATION PHASE ==========
        print("\n[PHASE 3: VERIFICATION]")
        verification_result, verify_message = self.verifier.verify_response(
            execution_result, ticket_context
        )
        self.communication_log.append(verify_message)
        print(f"Groundedness score: {verification_result.groundedness_score:.2f}")
        print(f"Hallucination detected: {verification_result.hallucination_detected}")
        print(f"Verification passed: {verification_result.verification_passed}")
        
        # Compile final result
        result = {
            "ticket_id": ticket_id,
            "plan": asdict(plan),
            "execution": asdict(execution_result),
            "verification": asdict(verification_result),
            "final_response": verification_result.final_response,
            "metrics": {
                "groundedness_score": verification_result.groundedness_score,
                "hallucination_detected": verification_result.hallucination_detected,
                "plan_confidence": plan.estimated_confidence,
                "execution_success": execution_result.success,
                "verification_passed": verification_result.verification_passed
            },
            "communication_log": [m.to_dict() for m in self.communication_log[-3:]]
        }
        
        # Store to memory if available
        if self.memory:
            resolution_status = "resolved" if verification_result.verification_passed else "pending"
            if not execution_result.success:
                resolution_status = "escalated"
            
            self.memory.store_interaction(
                task_id=ticket_id,
                query=description,
                response=verification_result.final_response,
                category=category,
                resolution_status=resolution_status,
                groundedness_score=verification_result.groundedness_score,
                confidence_score=plan.estimated_confidence,
                actions_taken=execution_result.tools_used
            )
        
        return result
    
    def get_communication_trace(self) -> List[Dict]:
        """Get the full inter-agent communication trace"""
        return [m.to_dict() for m in self.communication_log]


if __name__ == "__main__":
    print("Agent Roles module loaded successfully!")
    print("Available classes: PlannerAgent, ExecutorAgent, VerifierAgent, AgentOrchestrator")
