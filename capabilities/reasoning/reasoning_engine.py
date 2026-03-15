"""
Reasoning Engine: CoT, ReAct, and Tree-of-Thought planning strategies.

Implements three key reasoning paradigms:
- Chain-of-Thought (CoT): Step-by-step reasoning before answering
- ReAct: Interleaved Reasoning + Acting with tool calls
- Tree-of-Thought (ToT): Branching exploration of multiple reasoning paths
"""

from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class ThoughtStep:
    """A single reasoning step."""

    thought: str
    action: str | None = None
    action_input: dict[str, Any] | None = None
    observation: str | None = None
    step_type: str = "thought"  # "thought", "action", "observation", "answer"


@dataclass
class ReasoningResult:
    """Final result from a reasoning process."""

    answer: str
    reasoning_steps: list[ThoughtStep] = field(default_factory=list)
    strategy: str = "unknown"
    confidence: float = 1.0
    token_count_estimate: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "strategy": self.strategy,
            "confidence": self.confidence,
            "steps": len(self.reasoning_steps),
            "reasoning": [s.thought for s in self.reasoning_steps if s.thought],
        }


@dataclass
class TreeNode:
    """A node in the Tree-of-Thought exploration tree."""

    thought: str
    score: float = 0.0
    depth: int = 0
    parent: TreeNode | None = None
    children: list[TreeNode] = field(default_factory=list)
    is_terminal: bool = False

    def path_to_root(self) -> list[str]:
        """Get reasoning path from root to this node."""
        path = []
        node: TreeNode | None = self
        while node:
            path.append(node.thought)
            node = node.parent
        return list(reversed(path))


# ---------------------------------------------------------------------------
# Base reasoning engine
# ---------------------------------------------------------------------------

class ReasoningEngine(ABC):
    """Abstract base class for reasoning strategies."""

    def __init__(self, llm_fn: Callable[[str], str] | None = None) -> None:
        self._llm_fn = llm_fn or self._mock_llm

    @staticmethod
    def _mock_llm(prompt: str) -> str:
        """Mock LLM for testing without API keys."""
        if "step" in prompt.lower() or "think" in prompt.lower():
            return (
                "Step 1: Understand the problem by breaking it into components.\n"
                "Step 2: Identify relevant information and constraints.\n"
                "Step 3: Apply reasoning to reach a logical conclusion.\n"
                "Final Answer: Based on the analysis, the answer is derived from the reasoning above."
            )
        if "action" in prompt.lower() or "react" in prompt.lower():
            return json.dumps({
                "thought": "I need to find relevant information to answer this question.",
                "action": "search",
                "action_input": {"query": "relevant search term"},
            })
        return "Based on the available information, the answer follows logically from the given context."

    @abstractmethod
    async def reason(
        self,
        query: str,
        context: str | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        **kwargs: Any,
    ) -> ReasoningResult:
        """Execute the reasoning strategy and return a result."""
        ...

    def _build_prompt(
        self,
        query: str,
        context: str | None = None,
        instructions: str = "",
    ) -> str:
        """Build a standardized prompt."""
        parts = []
        if instructions:
            parts.append(f"Instructions: {instructions}")
        if context:
            parts.append(f"Context:\n{context}")
        parts.append(f"Question: {query}")
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Chain-of-Thought (CoT) Engine
# ---------------------------------------------------------------------------

class ChainOfThoughtEngine(ReasoningEngine):
    """
    Chain-of-Thought reasoning: prompts the LLM to reason step-by-step
    before producing a final answer, improving accuracy on complex tasks.
    """

    COT_INSTRUCTIONS = (
        "Think through this step-by-step. Break the problem down, reason carefully, "
        "then provide a clear final answer. Format your response as numbered steps "
        "followed by 'Final Answer: [your answer]'."
    )

    def __init__(
        self,
        llm_fn: Callable[[str], str] | None = None,
        num_steps: int = 5,
        self_consistency_samples: int = 1,
    ) -> None:
        super().__init__(llm_fn)
        self.num_steps = num_steps
        self.self_consistency_samples = self_consistency_samples

    async def reason(
        self,
        query: str,
        context: str | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        **kwargs: Any,
    ) -> ReasoningResult:
        """Execute Chain-of-Thought reasoning."""
        instructions = self.COT_INSTRUCTIONS
        if self.num_steps:
            instructions += f" Use approximately {self.num_steps} reasoning steps."

        prompt = self._build_prompt(query, context, instructions)

        # Self-consistency: sample multiple times and take majority
        responses = []
        for _ in range(self.self_consistency_samples):
            if asyncio.iscoroutinefunction(self._llm_fn):
                response = await self._llm_fn(prompt)
            else:
                response = self._llm_fn(prompt)
            responses.append(response)

        # Parse the best response
        response = responses[0]  # In production: implement majority voting
        steps = self._parse_steps(response)
        answer = self._extract_answer(response)

        return ReasoningResult(
            answer=answer,
            reasoning_steps=steps,
            strategy="chain_of_thought",
            confidence=0.85,
            token_count_estimate=len(prompt.split()) + len(response.split()),
        )

    def _parse_steps(self, response: str) -> list[ThoughtStep]:
        """Parse numbered steps from CoT response."""
        steps = []
        lines = response.split("\n")
        for line in lines:
            stripped = line.strip()
            if stripped and (stripped[0].isdigit() or stripped.lower().startswith("step")):
                # Remove leading number/bullet
                thought = stripped.lstrip("0123456789.): ").lstrip("Step ").strip()
                if thought:
                    steps.append(ThoughtStep(thought=thought, step_type="thought"))
        return steps

    def _extract_answer(self, response: str) -> str:
        """Extract the final answer from CoT response."""
        markers = ["Final Answer:", "Therefore:", "In conclusion:", "Answer:"]
        for marker in markers:
            if marker.lower() in response.lower():
                idx = response.lower().find(marker.lower())
                return response[idx + len(marker):].strip().split("\n")[0].strip()
        # Return last non-empty line as fallback
        lines = [l.strip() for l in response.split("\n") if l.strip()]
        return lines[-1] if lines else response.strip()


# ---------------------------------------------------------------------------
# ReAct Engine
# ---------------------------------------------------------------------------

class ReActEngine(ReasoningEngine):
    """
    ReAct (Reasoning + Acting): Interleaves thinking with tool use.
    The agent produces Thought → Action → Observation cycles until
    it has enough information to produce a final answer.
    """

    MAX_ITERATIONS = 10

    REACT_SYSTEM = """You are an AI agent using the ReAct framework.
For each step, respond with a JSON object containing:
- "thought": Your reasoning about the current situation
- "action": The tool to use (or "finish" if ready to answer)
- "action_input": Parameters for the tool

Available tools: {tools}

When done, use action="finish" with action_input={{"answer": "your final answer"}}.
"""

    def __init__(
        self,
        llm_fn: Callable[[str], str] | None = None,
        max_iterations: int = MAX_ITERATIONS,
    ) -> None:
        super().__init__(llm_fn)
        self.max_iterations = max_iterations

    async def reason(
        self,
        query: str,
        context: str | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        **kwargs: Any,
    ) -> ReasoningResult:
        """Execute ReAct reasoning loop."""
        tools = tools or {}
        tool_descriptions = {name: fn.__doc__ or name for name, fn in tools.items()}

        system_prompt = self.REACT_SYSTEM.format(tools=json.dumps(tool_descriptions))
        scratchpad = f"Question: {query}\n"
        if context:
            scratchpad = f"Context: {context}\n\n{scratchpad}"

        steps: list[ThoughtStep] = []
        final_answer = ""

        for iteration in range(self.max_iterations):
            prompt = f"{system_prompt}\n\n{scratchpad}\nStep {iteration + 1}:"

            if asyncio.iscoroutinefunction(self._llm_fn):
                response = await self._llm_fn(prompt)
            else:
                response = self._llm_fn(prompt)

            # Parse JSON response
            step_data = self._parse_react_step(response)

            thought = step_data.get("thought", "")
            action = step_data.get("action", "")
            action_input = step_data.get("action_input", {})

            if action == "finish":
                final_answer = action_input.get("answer", response)
                steps.append(ThoughtStep(
                    thought=thought,
                    action="finish",
                    action_input=action_input,
                    step_type="answer",
                ))
                break

            # Execute tool
            observation = ""
            if action and action in tools:
                try:
                    tool_fn = tools[action]
                    if asyncio.iscoroutinefunction(tool_fn):
                        observation = str(await tool_fn(**action_input))
                    else:
                        observation = str(tool_fn(**action_input))
                except Exception as e:
                    observation = f"Tool error: {e}"
            elif action:
                observation = f"Tool '{action}' not found. Available: {list(tools.keys())}"

            step = ThoughtStep(
                thought=thought,
                action=action,
                action_input=action_input,
                observation=observation,
                step_type="action",
            )
            steps.append(step)
            scratchpad += f"\nThought: {thought}\nAction: {action}\nObservation: {observation}\n"

            logger.debug(f"ReAct step {iteration + 1}: {action} → {observation[:100]}")

        if not final_answer:
            final_answer = "Could not reach a conclusion within the iteration limit."

        return ReasoningResult(
            answer=final_answer,
            reasoning_steps=steps,
            strategy="react",
            confidence=0.9 if len(steps) < self.max_iterations else 0.5,
        )

    def _parse_react_step(self, response: str) -> dict[str, Any]:
        """Parse a ReAct step from LLM response."""
        # Try JSON first
        try:
            return json.loads(response.strip())
        except (json.JSONDecodeError, ValueError):
            pass

        # Try extracting JSON block from markdown
        import re
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except (json.JSONDecodeError, ValueError):
                pass

        # Fallback: finish with the raw response
        return {
            "thought": "Parsing the response",
            "action": "finish",
            "action_input": {"answer": response},
        }


# ---------------------------------------------------------------------------
# Tree-of-Thought (ToT) Engine
# ---------------------------------------------------------------------------

class TreeOfThoughtEngine(ReasoningEngine):
    """
    Tree-of-Thought: Explores multiple reasoning branches, scores each,
    and selects the best path. Effective for complex problem-solving
    where the optimal solution path is not immediately clear.
    """

    def __init__(
        self,
        llm_fn: Callable[[str], str] | None = None,
        branching_factor: int = 3,
        max_depth: int = 3,
        beam_width: int = 2,
        score_fn: Callable[[str], float] | None = None,
    ) -> None:
        super().__init__(llm_fn)
        self.branching_factor = branching_factor
        self.max_depth = max_depth
        self.beam_width = beam_width
        self._score_fn = score_fn or self._default_score

    @staticmethod
    def _default_score(thought: str) -> float:
        """Simple heuristic scorer based on thought quality indicators."""
        score = 0.5
        positive = ["therefore", "because", "since", "clearly", "evidence", "conclude"]
        negative = ["maybe", "might", "unclear", "unsure", "possibly"]
        for word in positive:
            if word in thought.lower():
                score += 0.08
        for word in negative:
            if word in thought.lower():
                score -= 0.05
        return min(max(score, 0.1), 1.0)

    async def _generate_thoughts(
        self,
        problem: str,
        current_path: list[str],
        n: int,
    ) -> list[str]:
        """Generate N candidate next thoughts for the current path."""
        path_str = "\n".join(f"- {t}" for t in current_path)
        prompt = (
            f"Problem: {problem}\n\n"
            f"Reasoning so far:\n{path_str}\n\n"
            f"Generate {n} different next reasoning steps. "
            f"Each should explore a different angle. "
            f"Format as a numbered list."
        )

        if asyncio.iscoroutinefunction(self._llm_fn):
            response = await self._llm_fn(prompt)
        else:
            response = self._llm_fn(prompt)

        # Parse numbered list
        thoughts = []
        for line in response.split("\n"):
            stripped = line.strip().lstrip("0123456789.). ").strip()
            if stripped and len(stripped) > 10:
                thoughts.append(stripped)
        return thoughts[:n]

    async def _generate_answer(self, problem: str, path: list[str]) -> str:
        """Generate final answer from the best reasoning path."""
        prompt = (
            f"Problem: {problem}\n\n"
            f"Reasoning path:\n" + "\n".join(f"{i+1}. {t}" for i, t in enumerate(path)) +
            "\n\nBased on this reasoning, provide a clear final answer:"
        )
        if asyncio.iscoroutinefunction(self._llm_fn):
            return await self._llm_fn(prompt)
        return self._llm_fn(prompt)

    async def reason(
        self,
        query: str,
        context: str | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        **kwargs: Any,
    ) -> ReasoningResult:
        """Execute Tree-of-Thought reasoning with beam search."""
        problem = f"{context}\n\n{query}" if context else query

        # BFS beam search
        beams: list[TreeNode] = [
            TreeNode(thought=f"Problem: {query}", score=1.0, depth=0)
        ]

        all_steps: list[ThoughtStep] = []

        for depth in range(1, self.max_depth + 1):
            candidates: list[TreeNode] = []

            for node in beams:
                path = node.path_to_root()
                new_thoughts = await self._generate_thoughts(
                    problem, path, self.branching_factor
                )

                for thought in new_thoughts:
                    score = self._score_fn(thought)
                    child = TreeNode(
                        thought=thought,
                        score=score,
                        depth=depth,
                        parent=node,
                    )
                    node.children.append(child)
                    candidates.append(child)
                    all_steps.append(ThoughtStep(
                        thought=thought,
                        step_type="thought",
                        action_input={"score": score, "depth": depth},
                    ))

            # Beam pruning: keep top-K by score
            candidates.sort(key=lambda n: n.score, reverse=True)
            beams = candidates[:self.beam_width]
            logger.debug(f"ToT depth {depth}: {len(candidates)} candidates, "
                         f"best score={beams[0].score:.3f}")

        # Select best path and generate answer
        best_node = max(beams, key=lambda n: n.score) if beams else TreeNode(thought="")
        best_path = best_node.path_to_root()
        answer = await self._generate_answer(problem, best_path)

        return ReasoningResult(
            answer=answer,
            reasoning_steps=all_steps,
            strategy="tree_of_thought",
            confidence=best_node.score,
            metadata={
                "best_path_length": len(best_path),
                "total_nodes_explored": len(all_steps),
            },
        )


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def get_reasoning_engine(
    strategy: str = "react",
    llm_fn: Callable[[str], str] | None = None,
    **kwargs: Any,
) -> ReasoningEngine:
    """
    Factory for creating reasoning engines by strategy name.

    Args:
        strategy: 'cot', 'react', or 'tot'
        llm_fn: LLM callable (sync or async)
        **kwargs: Strategy-specific parameters

    Returns:
        Configured reasoning engine instance
    """
    engines: dict[str, type[ReasoningEngine]] = {
        "cot": ChainOfThoughtEngine,
        "chain_of_thought": ChainOfThoughtEngine,
        "react": ReActEngine,
        "tot": TreeOfThoughtEngine,
        "tree_of_thought": TreeOfThoughtEngine,
    }
    if strategy not in engines:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {list(engines)}")
    return engines[strategy](llm_fn=llm_fn, **kwargs)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

async def main() -> None:
    query = "A snail is at the bottom of a 10-foot well. Each day it climbs 3 feet but slides back 2 feet at night. How many days to escape?"

    for strategy in ["cot", "react", "tot"]:
        print(f"\n{'='*60}")
        print(f"Strategy: {strategy.upper()}")
        print("=" * 60)
        engine = get_reasoning_engine(strategy)
        result = await engine.reason(query)
        print(f"Answer: {result.answer[:200]}")
        print(f"Steps: {len(result.reasoning_steps)} | Confidence: {result.confidence:.0%}")


if __name__ == "__main__":
    asyncio.run(main())
