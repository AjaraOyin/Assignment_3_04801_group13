"""
Memory Module - Persistent State Management
=====================================================
Implements two distinct memory types:
1. Short-term memory (session-level context) - In-memory dictionary
2. Persistent memory (SQLite database) - For long-term storage

Memory Policies:
- Write Policy: Store user preferences, task history, tool outputs, performance metrics
- Read Policy: Consult memory at session start and during planning
- Pruning Strategy: Summarize old interactions, remove entries older than 30 days

Usage:
    from memory_module import MemoryManager
    memory = MemoryManager()
    memory.store_interaction(user_id, query, response, metrics)
"""

import os
import json
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict, field
from pathlib import Path


@dataclass
class UserPreferences:
    """User preferences data model"""
    user_id: str
    preferred_communication_style: str = "technical"  # technical, simple, detailed
    escalation_threshold: float = 0.5
    notification_preference: str = "email"
    timezone: str = "UTC"
    last_updated: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class TaskHistory:
    """Task/ticket history entry"""
    task_id: str
    user_id: str
    query: str
    response: str
    category: str
    resolution_status: str  # resolved, escalated, pending
    groundedness_score: float
    confidence_score: float
    actions_taken: List[Dict]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class PerformanceMetric:
    """Performance metric entry"""
    metric_id: str
    task_id: str
    metric_type: str  # groundedness, tool_accuracy, completion_rate, etc.
    value: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ShortTermMemory:
    """
    Session-level context memory.
    Stores current conversation state, recent tool outputs, and planning context.
    """
    
    def __init__(self, max_context_size: int = 20):
        self.max_context_size = max_context_size
        self._context: Dict[str, Any] = {}
        self._conversation_history: List[Dict] = []
        self._tool_outputs: List[Dict] = []
        self._current_plan: Optional[Dict] = None
        self._session_start = datetime.now().isoformat()
    
    def add_to_conversation(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a message to conversation history"""
        entry = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        self._conversation_history.append(entry)
        
        # Prune if exceeds max size
        if len(self._conversation_history) > self.max_context_size:
            self._conversation_history = self._conversation_history[-self.max_context_size:]
    
    def add_tool_output(self, tool_name: str, arguments: Dict, result: Dict):
        """Store tool execution result"""
        self._tool_outputs.append({
            "tool": tool_name,
            "arguments": arguments,
            "result": result,
            "timestamp": datetime.now().isoformat()
        })
    
    def set_current_plan(self, plan: Dict):
        """Set the current execution plan"""
        self._current_plan = plan
    
    def get_current_plan(self) -> Optional[Dict]:
        """Get the current execution plan"""
        return self._current_plan
    
    def get_conversation_history(self) -> List[Dict]:
        """Get conversation history"""
        return self._conversation_history.copy()
    
    def get_recent_tool_outputs(self, limit: int = 5) -> List[Dict]:
        """Get recent tool outputs"""
        return self._tool_outputs[-limit:]
    
    def set_context(self, key: str, value: Any):
        """Set a context variable"""
        self._context[key] = value
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """Get a context variable"""
        return self._context.get(key, default)
    
    def get_session_summary(self) -> Dict:
        """Get summary of current session"""
        return {
            "session_start": self._session_start,
            "messages_count": len(self._conversation_history),
            "tools_used": len(self._tool_outputs),
            "has_active_plan": self._current_plan is not None,
            "context_keys": list(self._context.keys())
        }
    
    def clear(self):
        """Clear all session memory"""
        self._context = {}
        self._conversation_history = []
        self._tool_outputs = []
        self._current_plan = None
        self._session_start = datetime.now().isoformat()


class PersistentMemory:
    """
    Long-term persistent storage using SQLite.
    Stores user preferences, task history, performance metrics.
    """
    
    def __init__(self, db_path: str = "./memory_db/agent_memory.db"):
        self.db_path = db_path
        
        # Ensure directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        
        self._init_database()
    
    def _init_database(self):
        """Initialize database tables"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # User preferences table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_preferences (
                    user_id TEXT PRIMARY KEY,
                    preferred_communication_style TEXT DEFAULT 'technical',
                    escalation_threshold REAL DEFAULT 0.5,
                    notification_preference TEXT DEFAULT 'email',
                    timezone TEXT DEFAULT 'UTC',
                    last_updated TEXT
                )
            """)
            
            # Task history table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS task_history (
                    task_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    query TEXT,
                    response TEXT,
                    category TEXT,
                    resolution_status TEXT,
                    groundedness_score REAL,
                    confidence_score REAL,
                    actions_taken TEXT,
                    timestamp TEXT,
                    FOREIGN KEY (user_id) REFERENCES user_preferences(user_id)
                )
            """)
            
            # Performance metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS performance_metrics (
                    metric_id TEXT PRIMARY KEY,
                    task_id TEXT,
                    metric_type TEXT,
                    value REAL,
                    timestamp TEXT,
                    FOREIGN KEY (task_id) REFERENCES task_history(task_id)
                )
            """)
            
            # Interaction summaries table (for pruning old interactions)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS interaction_summaries (
                    summary_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    summary_text TEXT,
                    period_start TEXT,
                    period_end TEXT,
                    tasks_count INTEGER,
                    avg_groundedness REAL,
                    avg_confidence REAL,
                    created_at TEXT
                )
            """)
            
            conn.commit()
    
    # ==================== User Preferences ====================
    
    def store_user_preferences(self, prefs: UserPreferences):
        """Store or update user preferences"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO user_preferences 
                (user_id, preferred_communication_style, escalation_threshold, 
                 notification_preference, timezone, last_updated)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                prefs.user_id,
                prefs.preferred_communication_style,
                prefs.escalation_threshold,
                prefs.notification_preference,
                prefs.timezone,
                prefs.last_updated
            ))
            conn.commit()
    
    def get_user_preferences(self, user_id: str) -> Optional[UserPreferences]:
        """Retrieve user preferences"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM user_preferences WHERE user_id = ?",
                (user_id,)
            )
            row = cursor.fetchone()
            
            if row:
                return UserPreferences(
                    user_id=row[0],
                    preferred_communication_style=row[1],
                    escalation_threshold=row[2],
                    notification_preference=row[3],
                    timezone=row[4],
                    last_updated=row[5]
                )
            return None
    
    # ==================== Task History ====================
    
    def store_task_history(self, task: TaskHistory):
        """Store a task history entry"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO task_history
                (task_id, user_id, query, response, category, resolution_status,
                 groundedness_score, confidence_score, actions_taken, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                task.task_id,
                task.user_id,
                task.query,
                task.response,
                task.category,
                task.resolution_status,
                task.groundedness_score,
                task.confidence_score,
                json.dumps(task.actions_taken),
                task.timestamp
            ))
            conn.commit()
    
    def get_task_history(self, user_id: str, limit: int = 10) -> List[TaskHistory]:
        """Get recent task history for a user"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM task_history 
                WHERE user_id = ? 
                ORDER BY timestamp DESC 
                LIMIT ?
            """, (user_id, limit))
            rows = cursor.fetchall()
            
            tasks = []
            for row in rows:
                tasks.append(TaskHistory(
                    task_id=row[0],
                    user_id=row[1],
                    query=row[2],
                    response=row[3],
                    category=row[4],
                    resolution_status=row[5],
                    groundedness_score=row[6],
                    confidence_score=row[7],
                    actions_taken=json.loads(row[8]) if row[8] else [],
                    timestamp=row[9]
                ))
            return tasks
    
    def get_similar_past_tasks(self, category: str, limit: int = 5) -> List[TaskHistory]:
        """Get past tasks with similar category (for reference)"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM task_history 
                WHERE category = ? AND resolution_status = 'resolved'
                ORDER BY groundedness_score DESC
                LIMIT ?
            """, (category, limit))
            rows = cursor.fetchall()
            
            tasks = []
            for row in rows:
                tasks.append(TaskHistory(
                    task_id=row[0],
                    user_id=row[1],
                    query=row[2],
                    response=row[3],
                    category=row[4],
                    resolution_status=row[5],
                    groundedness_score=row[6],
                    confidence_score=row[7],
                    actions_taken=json.loads(row[8]) if row[8] else [],
                    timestamp=row[9]
                ))
            return tasks
    
    # ==================== Performance Metrics ====================
    
    def store_metric(self, metric: PerformanceMetric):
        """Store a performance metric"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO performance_metrics
                (metric_id, task_id, metric_type, value, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (
                metric.metric_id,
                metric.task_id,
                metric.metric_type,
                metric.value,
                metric.timestamp
            ))
            conn.commit()
    
    def get_metrics_by_type(self, metric_type: str, limit: int = 100) -> List[PerformanceMetric]:
        """Get metrics of a specific type"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM performance_metrics 
                WHERE metric_type = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (metric_type, limit))
            rows = cursor.fetchall()
            
            return [
                PerformanceMetric(
                    metric_id=row[0],
                    task_id=row[1],
                    metric_type=row[2],
                    value=row[3],
                    timestamp=row[4]
                )
                for row in rows
            ]
    
    def get_average_metric(self, metric_type: str, days: int = 7) -> float:
        """Get average metric value over a time period"""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT AVG(value) FROM performance_metrics 
                WHERE metric_type = ? AND timestamp > ?
            """, (metric_type, cutoff))
            result = cursor.fetchone()[0]
            return result if result else 0.0
    
    # ==================== Memory Pruning ====================
    
    def prune_old_entries(self, days: int = 30):
        """
        Memory Pruning Strategy:
        1. Summarize interactions older than `days`
        2. Store summary
        3. Delete detailed old entries
        """
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get old tasks to summarize
            cursor.execute("""
                SELECT user_id, COUNT(*), AVG(groundedness_score), AVG(confidence_score),
                       MIN(timestamp), MAX(timestamp)
                FROM task_history 
                WHERE timestamp < ?
                GROUP BY user_id
            """, (cutoff,))
            
            summaries = cursor.fetchall()
            
            for summary in summaries:
                user_id, count, avg_ground, avg_conf, period_start, period_end = summary
                
                # Create summary entry
                summary_id = f"summary_{user_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
                summary_text = f"User {user_id} had {count} interactions from {period_start} to {period_end}. "
                summary_text += f"Average groundedness: {avg_ground:.2f}, Average confidence: {avg_conf:.2f}"
                
                cursor.execute("""
                    INSERT INTO interaction_summaries
                    (summary_id, user_id, summary_text, period_start, period_end, 
                     tasks_count, avg_groundedness, avg_confidence, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    summary_id, user_id, summary_text, period_start, period_end,
                    count, avg_ground, avg_conf, datetime.now().isoformat()
                ))
            
            # Delete old detailed entries
            cursor.execute("DELETE FROM task_history WHERE timestamp < ?", (cutoff,))
            cursor.execute("DELETE FROM performance_metrics WHERE timestamp < ?", (cutoff,))
            
            conn.commit()
            
            return len(summaries)
    
    def get_user_summary(self, user_id: str) -> Dict:
        """Get aggregated summary for a user"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Recent task stats
            cursor.execute("""
                SELECT COUNT(*), AVG(groundedness_score), AVG(confidence_score),
                       SUM(CASE WHEN resolution_status = 'resolved' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN resolution_status = 'escalated' THEN 1 ELSE 0 END)
                FROM task_history 
                WHERE user_id = ?
            """, (user_id,))
            
            stats = cursor.fetchone()
            
            # Historical summaries
            cursor.execute("""
                SELECT summary_text, tasks_count, avg_groundedness, avg_confidence
                FROM interaction_summaries
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT 5
            """, (user_id,))
            
            historical = cursor.fetchall()
            
            return {
                "user_id": user_id,
                "recent_tasks": stats[0] or 0,
                "avg_groundedness": stats[1] or 0.0,
                "avg_confidence": stats[2] or 0.0,
                "resolved_count": stats[3] or 0,
                "escalated_count": stats[4] or 0,
                "historical_summaries": [
                    {
                        "summary": h[0],
                        "tasks_count": h[1],
                        "avg_groundedness": h[2],
                        "avg_confidence": h[3]
                    }
                    for h in historical
                ]
            }


class MemoryManager:
    """
    Unified memory manager combining short-term and persistent memory.
    
    Memory Write Policy:
    - User preferences: On first interaction or when user explicitly updates
    - Task history: After each task completion
    - Performance metrics: After each task with metric values
    
    Memory Read Policy:
    - User preferences: At session start
    - Task history: During planning phase to find similar past issues
    - Performance metrics: For adaptive control thresholds
    
    Memory Pruning:
    - Automatic pruning of entries older than 30 days
    - Summarization before deletion
    """
    
    def __init__(self, db_path: str = "./memory_db/agent_memory.db"):
        self.short_term = ShortTermMemory()
        self.persistent = PersistentMemory(db_path)
        self._current_user_id: Optional[str] = None
    
    def start_session(self, user_id: str):
        """
        Start a new session for a user.
        Loads user preferences and recent context.
        """
        self.short_term.clear()
        self._current_user_id = user_id
        
        # Load user preferences
        prefs = self.persistent.get_user_preferences(user_id)
        if prefs:
            self.short_term.set_context("user_preferences", asdict(prefs))
            self.short_term.set_context("escalation_threshold", prefs.escalation_threshold)
        else:
            # Create default preferences for new user
            default_prefs = UserPreferences(user_id=user_id)
            self.persistent.store_user_preferences(default_prefs)
            self.short_term.set_context("user_preferences", asdict(default_prefs))
            self.short_term.set_context("escalation_threshold", default_prefs.escalation_threshold)
        
        # Load recent task history summary
        recent_tasks = self.persistent.get_task_history(user_id, limit=5)
        if recent_tasks:
            self.short_term.set_context("recent_tasks_summary", [
                {"task_id": t.task_id, "category": t.category, "status": t.resolution_status}
                for t in recent_tasks
            ])
        
        return {
            "session_started": True,
            "user_id": user_id,
            "has_history": len(recent_tasks) > 0 if recent_tasks else False
        }
    
    def store_interaction(
        self,
        task_id: str,
        query: str,
        response: str,
        category: str,
        resolution_status: str,
        groundedness_score: float,
        confidence_score: float,
        actions_taken: List[Dict]
    ):
        """Store a completed interaction to persistent memory"""
        if not self._current_user_id:
            raise ValueError("No active session. Call start_session first.")
        
        task = TaskHistory(
            task_id=task_id,
            user_id=self._current_user_id,
            query=query,
            response=response,
            category=category,
            resolution_status=resolution_status,
            groundedness_score=groundedness_score,
            confidence_score=confidence_score,
            actions_taken=actions_taken
        )
        
        self.persistent.store_task_history(task)
        
        # Store metrics
        import uuid
        metrics = [
            PerformanceMetric(
                metric_id=str(uuid.uuid4()),
                task_id=task_id,
                metric_type="groundedness",
                value=groundedness_score
            ),
            PerformanceMetric(
                metric_id=str(uuid.uuid4()),
                task_id=task_id,
                metric_type="confidence",
                value=confidence_score
            )
        ]
        
        for metric in metrics:
            self.persistent.store_metric(metric)
        
        return task
    
    def get_similar_past_solutions(self, category: str) -> List[Dict]:
        """Get successful past solutions for similar issues"""
        past_tasks = self.persistent.get_similar_past_tasks(category, limit=3)
        return [
            {
                "task_id": t.task_id,
                "query": t.query,
                "response": t.response[:500] + "..." if len(t.response) > 500 else t.response,
                "actions": t.actions_taken,
                "groundedness": t.groundedness_score
            }
            for t in past_tasks
        ]
    
    def update_user_preference(self, key: str, value: Any):
        """Update a specific user preference"""
        if not self._current_user_id:
            return
        
        prefs = self.persistent.get_user_preferences(self._current_user_id)
        if prefs:
            if hasattr(prefs, key):
                setattr(prefs, key, value)
                prefs.last_updated = datetime.now().isoformat()
                self.persistent.store_user_preferences(prefs)
                self.short_term.set_context(f"user_preferences.{key}", value)
    
    def get_performance_summary(self) -> Dict:
        """Get overall performance metrics summary"""
        return {
            "avg_groundedness_7d": self.persistent.get_average_metric("groundedness", 7),
            "avg_confidence_7d": self.persistent.get_average_metric("confidence", 7),
            "avg_groundedness_30d": self.persistent.get_average_metric("groundedness", 30),
            "avg_confidence_30d": self.persistent.get_average_metric("confidence", 30)
        }
    
    def run_maintenance(self, prune_days: int = 30):
        """Run memory maintenance (pruning)"""
        pruned = self.persistent.prune_old_entries(prune_days)
        return {"summaries_created": pruned}
    
    def end_session(self):
        """End current session"""
        session_summary = self.short_term.get_session_summary()
        self.short_term.clear()
        self._current_user_id = None
        return session_summary


if __name__ == "__main__":
    # Test the memory module
    print("Testing Memory Module...")
    
    memory = MemoryManager(db_path="./test_memory_db/test.db")
    
    # Start session
    session_info = memory.start_session("john.doe@company.com")
    print(f"Session started: {session_info}")
    
    # Store an interaction
    memory.store_interaction(
        task_id="TEST001",
        query="Cannot login to my account",
        response="I've unlocked your account and reset your password.",
        category="account_management",
        resolution_status="resolved",
        groundedness_score=0.85,
        confidence_score=0.9,
        actions_taken=[{"tool": "active_directory_tool", "action": "unlock_account"}]
    )
    
    # Get similar past solutions
    solutions = memory.get_similar_past_solutions("account_management")
    print(f"Similar past solutions: {len(solutions)}")
    
    # Get performance summary
    perf = memory.get_performance_summary()
    print(f"Performance summary: {perf}")
    
    # End session
    summary = memory.end_session()
    print(f"Session ended: {summary}")
    
    print("\nMemory module test complete!")
