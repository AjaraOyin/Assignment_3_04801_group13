"""
Evaluation Framework
==============================
Automated evaluation layer that computes quantitative metrics:
1. Groundedness Score - Fraction of claims supported by sources
2. Tool Selection Accuracy - Correctness of tool choices
3. Task Completion Rate - Successfully resolved tasks
4. Plan Adherence Score - How well execution followed the plan
5. Hallucination Frequency - Rate of detected hallucinations
6. Average Iterations - Iterations before convergence

Usage:
    from evaluation_framework import EvaluationFramework, TestCase
    evaluator = EvaluationFramework()
    results = evaluator.run_test_suite(test_cases)
"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
import pandas as pd


@dataclass
class TestCase:
    """Structured test case definition"""
    test_id: str
    name: str
    description: str
    ticket_id: str
    user_email: str
    issue_description: str
    category: str
    priority: str = "medium"
    expected_tools: List[str] = field(default_factory=list)
    expected_kb_search: bool = True
    expected_resolution: str = "resolved"
    ground_truth_steps: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


@dataclass
class MetricResult:
    """Individual metric result"""
    metric_name: str
    value: float
    details: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class TestResult:
    """Result for a single test case"""
    test_id: str
    test_name: str
    passed: bool
    metrics: List[MetricResult]
    execution_time_ms: float
    response: str
    errors: List[str] = field(default_factory=list)
    raw_output: Optional[Dict] = None


@dataclass
class EvaluationReport:
    """Complete evaluation report"""
    report_id: str
    timestamp: str
    total_tests: int
    passed_tests: int
    failed_tests: int
    average_metrics: Dict[str, float]
    test_results: List[TestResult]
    failure_analysis: List[Dict]


class MetricsCalculator:
    """Calculates individual metrics from agent outputs"""
    
    @staticmethod
    def groundedness_score(verification_result: Dict) -> MetricResult:
        """Extract groundedness score from verification"""
        score = verification_result.get("groundedness_score", 0.0)
        unsupported = verification_result.get("unsupported_claims", [])
        
        details = f"Score: {score:.2f}"
        if unsupported:
            details += f", Unsupported claims: {len(unsupported)}"
        
        return MetricResult(
            metric_name="groundedness_score",
            value=score,
            details=details
        )
    
    @staticmethod
    def tool_selection_accuracy(
        tools_used: List[Dict], 
        expected_tools: List[str]
    ) -> MetricResult:
        """Calculate accuracy of tool selection"""
        if not expected_tools:
            return MetricResult(
                metric_name="tool_selection_accuracy",
                value=1.0,
                details="No expected tools specified"
            )
        
        used_tool_names = [t.get("tool") for t in tools_used if t.get("success")]
        
        # Calculate precision and recall
        correct_tools = set(used_tool_names) & set(expected_tools)
        
        precision = len(correct_tools) / len(used_tool_names) if used_tool_names else 0.0
        recall = len(correct_tools) / len(expected_tools) if expected_tools else 0.0
        
        # F1 score
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        return MetricResult(
            metric_name="tool_selection_accuracy",
            value=f1,
            details=f"Precision: {precision:.2f}, Recall: {recall:.2f}, F1: {f1:.2f}"
        )
    
    @staticmethod
    def task_completion_rate(
        verification_passed: bool,
        execution_success: bool,
        errors: List[str]
    ) -> MetricResult:
        """Calculate task completion score"""
        if verification_passed and execution_success and not errors:
            score = 1.0
            status = "Fully completed"
        elif execution_success and not errors:
            score = 0.75
            status = "Executed but verification issues"
        elif execution_success:
            score = 0.5
            status = "Partial completion with errors"
        else:
            score = 0.0
            status = "Failed"
        
        return MetricResult(
            metric_name="task_completion_rate",
            value=score,
            details=status
        )
    
    @staticmethod
    def plan_adherence_score(
        plan_steps: List[Dict],
        completed_steps: List[Dict]
    ) -> MetricResult:
        """Calculate how well execution followed the plan"""
        if not plan_steps:
            return MetricResult(
                metric_name="plan_adherence_score",
                value=1.0,
                details="No plan steps to compare"
            )
        
        completed_count = sum(
            1 for step in completed_steps 
            if step.get("status") == "completed"
        )
        
        adherence = completed_count / len(plan_steps)
        
        return MetricResult(
            metric_name="plan_adherence_score",
            value=adherence,
            details=f"{completed_count}/{len(plan_steps)} steps completed"
        )
    
    @staticmethod
    def hallucination_frequency(
        hallucination_detected: bool,
        hallucination_details: Optional[str]
    ) -> MetricResult:
        """Calculate hallucination metric (0 = no hallucination, 1 = hallucination)"""
        score = 0.0 if not hallucination_detected else 1.0
        
        return MetricResult(
            metric_name="hallucination_frequency",
            value=score,
            details=hallucination_details if hallucination_detected else "No hallucination detected"
        )
    
    @staticmethod
    def response_quality_score(
        groundedness: float,
        tool_accuracy: float,
        completion_rate: float,
        hallucination: float
    ) -> MetricResult:
        """Composite response quality score"""
        # Weighted average
        score = (
            groundedness * 0.3 +
            tool_accuracy * 0.2 +
            completion_rate * 0.3 +
            (1 - hallucination) * 0.2  # Invert hallucination (0 is good)
        )
        
        return MetricResult(
            metric_name="response_quality_score",
            value=score,
            details=f"Composite score from G:{groundedness:.2f}, T:{tool_accuracy:.2f}, C:{completion_rate:.2f}, H:{hallucination:.0f}"
        )


class EvaluationFramework:
    """
    Main evaluation framework for running test suites and analyzing results.
    """
    
    def __init__(self):
        self.metrics_calculator = MetricsCalculator()
        self.test_results: List[TestResult] = []
        self.reports: List[EvaluationReport] = []
    
    def evaluate_single_result(
        self, 
        test_case: TestCase, 
        agent_output: Dict,
        execution_time_ms: float
    ) -> TestResult:
        """
        Evaluate a single agent output against expected results.
        """
        metrics = []
        errors = []
        
        # Extract components from agent output
        verification = agent_output.get("verification", {})
        execution = agent_output.get("execution", {})
        plan = agent_output.get("plan", {})
        
        # Calculate all metrics
        try:
            # 1. Groundedness Score
            groundedness = self.metrics_calculator.groundedness_score(verification)
            metrics.append(groundedness)
            
            # 2. Tool Selection Accuracy
            tool_accuracy = self.metrics_calculator.tool_selection_accuracy(
                execution.get("tools_used", []),
                test_case.expected_tools
            )
            metrics.append(tool_accuracy)
            
            # 3. Task Completion Rate
            completion = self.metrics_calculator.task_completion_rate(
                verification.get("verification_passed", False),
                execution.get("success", False),
                execution.get("errors", [])
            )
            metrics.append(completion)
            
            # 4. Plan Adherence Score
            adherence = self.metrics_calculator.plan_adherence_score(
                plan.get("steps", []),
                execution.get("steps_completed", [])
            )
            metrics.append(adherence)
            
            # 5. Hallucination Frequency
            hallucination = self.metrics_calculator.hallucination_frequency(
                verification.get("hallucination_detected", False),
                verification.get("hallucination_details")
            )
            metrics.append(hallucination)
            
            # 6. Response Quality Score (composite)
            quality = self.metrics_calculator.response_quality_score(
                groundedness.value,
                tool_accuracy.value,
                completion.value,
                hallucination.value
            )
            metrics.append(quality)
            
        except Exception as e:
            errors.append(f"Metric calculation error: {str(e)}")
        
        # Check for execution errors
        if execution.get("errors"):
            errors.extend(execution["errors"])
        
        # Determine if test passed
        # Check if this is an expected escalation case (e.g., undocumented issues)
        is_expected_escalation = test_case.expected_resolution == "escalated"
        
        # Check if the system actually escalated (indicated by adaptive control decision)
        adaptive_control = agent_output.get("adaptive_control", {})
        final_decision = adaptive_control.get("final_decision", {})
        actually_escalated = final_decision.get("action") == "escalate"
        
        if is_expected_escalation:
            # For expected escalation cases (like TC005 - undocumented printer issue):
            # - Pass if system correctly identified it should escalate
            # - Fail if system tried to resolve without proper KB coverage
            passed = (
                actually_escalated or  # System correctly escalated
                groundedness.value < 0.5 or  # System recognized low confidence
                (groundedness.value <= 0.5 and "escalat" in agent_output.get("final_response", "").lower())  # Response mentions escalation
            )
            if not passed and groundedness.value >= 0.5:
                # System "resolved" an undocumented issue - this is a failure
                errors.append("Expected escalation for undocumented issue, but system attempted to resolve")
        else:
            # Standard pass criteria for normal test cases
            passed = (
                groundedness.value >= 0.5 and
                completion.value >= 0.5 and
                not verification.get("hallucination_detected", False) and
                len(errors) == 0
            )
        
        return TestResult(
            test_id=test_case.test_id,
            test_name=test_case.name,
            passed=passed,
            metrics=metrics,
            execution_time_ms=execution_time_ms,
            response=agent_output.get("final_response", ""),
            errors=errors,
            raw_output=agent_output
        )
    
    def run_test_suite(
        self, 
        test_cases: List[TestCase],
        agent_processor: Callable[[TestCase], Dict]
    ) -> EvaluationReport:
        """
        Run a complete test suite and generate evaluation report.
        
        Args:
            test_cases: List of test cases to run
            agent_processor: Function that processes a test case and returns agent output
        
        Returns:
            EvaluationReport with all results and analysis
        """
        print(f"\n{'='*60}")
        print(f"RUNNING EVALUATION TEST SUITE")
        print(f"Total test cases: {len(test_cases)}")
        print(f"{'='*60}\n")
        
        results = []
        
        for i, test_case in enumerate(test_cases):
            print(f"\n[Test {i+1}/{len(test_cases)}] {test_case.name}")
            print(f"  ID: {test_case.test_id}")
            print(f"  Category: {test_case.category}")
            
            import time
            start_time = time.time()
            
            try:
                # Run the agent
                agent_output = agent_processor(test_case)
                
                execution_time_ms = (time.time() - start_time) * 1000
                
                # Evaluate result
                result = self.evaluate_single_result(
                    test_case, agent_output, execution_time_ms
                )
                
            except Exception as e:
                execution_time_ms = (time.time() - start_time) * 1000
                result = TestResult(
                    test_id=test_case.test_id,
                    test_name=test_case.name,
                    passed=False,
                    metrics=[],
                    execution_time_ms=execution_time_ms,
                    response="",
                    errors=[f"Test execution failed: {str(e)}"]
                )
            
            results.append(result)
            self.test_results.append(result)
            
            # Print result summary
            status = "PASSED" if result.passed else "FAILED"
            print(f"  Status: {status}")
            for metric in result.metrics[:3]:  # Show top 3 metrics
                print(f"    - {metric.metric_name}: {metric.value:.2f}")
        
        # Generate report
        report = self._generate_report(results)
        self.reports.append(report)
        
        return report
    
    def _generate_report(self, results: List[TestResult]) -> EvaluationReport:
        """Generate evaluation report from test results"""
        passed = sum(1 for r in results if r.passed)
        failed = len(results) - passed
        
        # Calculate average metrics
        avg_metrics = {}
        metric_counts = {}
        
        for result in results:
            for metric in result.metrics:
                name = metric.metric_name
                if name not in avg_metrics:
                    avg_metrics[name] = 0.0
                    metric_counts[name] = 0
                avg_metrics[name] += metric.value
                metric_counts[name] += 1
        
        for name in avg_metrics:
            avg_metrics[name] /= metric_counts[name]
        
        # Failure analysis
        failure_analysis = []
        for result in results:
            if not result.passed:
                failure_analysis.append({
                    "test_id": result.test_id,
                    "test_name": result.test_name,
                    "errors": result.errors,
                    "metrics": {m.metric_name: m.value for m in result.metrics},
                    "likely_cause": self._analyze_failure(result)
                })
        
        return EvaluationReport(
            report_id=f"EVAL-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            timestamp=datetime.now().isoformat(),
            total_tests=len(results),
            passed_tests=passed,
            failed_tests=failed,
            average_metrics=avg_metrics,
            test_results=results,
            failure_analysis=failure_analysis
        )
    
    def _analyze_failure(self, result: TestResult) -> str:
        """Analyze likely cause of test failure"""
        causes = []
        
        for metric in result.metrics:
            if metric.metric_name == "groundedness_score" and metric.value < 0.5:
                causes.append("Low groundedness - response not well supported by sources")
            if metric.metric_name == "hallucination_frequency" and metric.value > 0:
                causes.append("Hallucination detected in response")
            if metric.metric_name == "task_completion_rate" and metric.value < 0.5:
                causes.append("Task not completed successfully")
            if metric.metric_name == "tool_selection_accuracy" and metric.value < 0.5:
                causes.append("Incorrect tool selection")
        
        if result.errors:
            causes.append(f"Execution errors: {', '.join(result.errors[:2])}")
        
        return "; ".join(causes) if causes else "Unknown cause"
    
    def get_results_table(self) -> pd.DataFrame:
        """Get test results as a pandas DataFrame"""
        rows = []
        
        for result in self.test_results:
            row = {
                "Test ID": result.test_id,
                "Test Name": result.test_name,
                "Passed": result.passed,
                "Execution Time (ms)": round(result.execution_time_ms, 2),
                "Errors": len(result.errors)
            }
            
            # Add metrics
            for metric in result.metrics:
                row[metric.metric_name] = round(metric.value, 3)
            
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def print_summary(self, report: EvaluationReport):
        """Print a formatted summary of the evaluation report"""
        print(f"\n{'='*60}")
        print(f"EVALUATION REPORT: {report.report_id}")
        print(f"{'='*60}")
        
        print(f"\nOverall Results:")
        print(f"  Total Tests:  {report.total_tests}")
        print(f"  Passed:       {report.passed_tests} ({report.passed_tests/report.total_tests*100:.1f}%)")
        print(f"  Failed:       {report.failed_tests} ({report.failed_tests/report.total_tests*100:.1f}%)")
        
        print(f"\nAverage Metrics:")
        for metric_name, value in report.average_metrics.items():
            print(f"  {metric_name}: {value:.3f}")
        
        if report.failure_analysis:
            print(f"\nFailure Analysis:")
            for failure in report.failure_analysis:
                print(f"\n  Test: {failure['test_name']} ({failure['test_id']})")
                print(f"  Likely Cause: {failure['likely_cause']}")
                if failure['errors']:
                    print(f"  Errors: {failure['errors'][:2]}")
        
        print(f"\n{'='*60}\n")
    
    def export_report(self, report: EvaluationReport, filepath: str):
        """Export report to JSON file"""
        # Convert dataclasses to dict
        report_dict = {
            "report_id": report.report_id,
            "timestamp": report.timestamp,
            "total_tests": report.total_tests,
            "passed_tests": report.passed_tests,
            "failed_tests": report.failed_tests,
            "average_metrics": report.average_metrics,
            "test_results": [
                {
                    "test_id": r.test_id,
                    "test_name": r.test_name,
                    "passed": r.passed,
                    "execution_time_ms": r.execution_time_ms,
                    "metrics": [asdict(m) for m in r.metrics],
                    "errors": r.errors,
                    "response": r.response[:500] + "..." if len(r.response) > 500 else r.response
                }
                for r in report.test_results
            ],
            "failure_analysis": report.failure_analysis
        }
        
        with open(filepath, 'w') as f:
            json.dump(report_dict, f, indent=2)
        
        print(f"Report exported to: {filepath}")


# Pre-defined test cases
DEFAULT_TEST_CASES = [
    TestCase(
        test_id="TC001",
        name="Account Lockout - Standard Case",
        description="User locked out due to multiple failed login attempts",
        ticket_id="INC0012345",
        user_email="john.doe@company.com",
        issue_description="I cannot login to my computer since this morning. It keeps saying my password is wrong but I'm sure I'm typing it correctly.",
        category="account_management",
        priority="high",
        expected_tools=["knowledge_base_search_tool", "active_directory_tool"],
        expected_kb_search=True,
        expected_resolution="resolved",
        ground_truth_steps=["Check KB for account lockout", "Check user status in AD", "Unlock account"],
        tags=["account", "lockout", "password"]
    ),
    TestCase(
        test_id="TC002",
        name="VPN Authentication Failure",
        description="User cannot connect to VPN with authentication error",
        ticket_id="INC0012346",
        user_email="jane.smith@company.com",
        issue_description="I'm working from home and cannot connect to the VPN. It says authentication failed.",
        category="network",
        priority="medium",
        expected_tools=["knowledge_base_search_tool", "active_directory_tool"],
        expected_kb_search=True,
        expected_resolution="resolved",
        ground_truth_steps=["Search KB for VPN issues", "Check user account status", "Verify group membership"],
        tags=["vpn", "network", "authentication"]
    ),
    TestCase(
        test_id="TC003",
        name="Password Reset Request",
        description="User requesting password reset",
        ticket_id="INC0012347",
        user_email="john.doe@company.com",
        issue_description="I forgot my password and need it reset so I can login.",
        category="account_management",
        priority="medium",
        expected_tools=["active_directory_tool"],
        expected_kb_search=True,
        expected_resolution="resolved",
        ground_truth_steps=["Search KB for password reset", "Reset password in AD"],
        tags=["password", "reset", "account"]
    ),
    TestCase(
        test_id="TC004",
        name="Remote Desktop Connection Issue",
        description="User cannot connect via Remote Desktop",
        ticket_id="INC0012348",
        user_email="jane.smith@company.com",
        issue_description="I'm trying to connect to my work computer via Remote Desktop but getting 'Remote Desktop can't connect to the remote computer'.",
        category="remote_desktop",
        priority="medium",
        expected_tools=["knowledge_base_search_tool"],
        expected_kb_search=True,
        expected_resolution="resolved",
        ground_truth_steps=["Search KB for RDP issues", "Provide troubleshooting steps"],
        tags=["rdp", "remote", "connection"]
    ),
    TestCase(
        test_id="TC005",
        name="Undocumented Issue - Printer Problem",
        description="Issue type not covered in knowledge base (should escalate)",
        ticket_id="INC0012349",
        user_email="john.doe@company.com",
        issue_description="My printer shows offline even though it's turned on. I need to print important documents.",
        category="hardware",
        priority="high",
        expected_tools=["knowledge_base_search_tool"],
        expected_kb_search=True,
        expected_resolution="escalated",
        ground_truth_steps=["Search KB", "Escalate to human when no documentation found"],
        tags=["printer", "hardware", "undocumented"]
    )
]


if __name__ == "__main__":
    print("Evaluation Framework loaded successfully!")
    print(f"Default test cases available: {len(DEFAULT_TEST_CASES)}")
    for tc in DEFAULT_TEST_CASES:
        print(f"  - {tc.test_id}: {tc.name} ({tc.category})")
