"""Evaluation-only replay of sanitized local function-tool outcomes.

This creates replacement fixture tools; it never invokes the original tool
or automatically records production data. Run in a test environment only.
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from typing import Any

from agents.tool import FunctionTool


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class ToolFixture:
    name: str
    arguments: dict[str, Any]
    outcome: Any


class ToolReplay:
    def __init__(self, fixtures: list[ToolFixture]):
        self._outcomes: dict[tuple[str, str], deque[Any]] = defaultdict(deque)
        for fixture in fixtures:
            self._outcomes[(fixture.name, _canonical(fixture.arguments))].append(
                copy.deepcopy(fixture.outcome)
            )
        self.matched = 0
        self.missing = 0

    def wrap(self, tool: FunctionTool) -> FunctionTool:
        """Replace only invocation on a copy, retaining the tool's schema and policies."""
        async def invoke(_context: Any, arguments: str) -> Any:
            try:
                key = (tool.name, _canonical(json.loads(arguments)))
            except (ValueError, TypeError):
                self.missing += 1
                raise ValueError("Invalid fixture invocation") from None
            queue = self._outcomes.get(key)
            if not queue:
                self.missing += 1
                raise LookupError(f"No replay fixture for tool {tool.name!r}")
            self.matched += 1
            return copy.deepcopy(queue.popleft())

        return replace(tool, on_invoke_tool=invoke)

    def report(self) -> dict[str, int]:
        """Report aggregate counts without exposing argument or outcome payloads."""
        return {
            "matched": self.matched,
            "missing": self.missing,
            "unused": sum(len(queue) for queue in self._outcomes.values()),
        }

    def assert_complete(self) -> None:
        report = self.report()
        if report["missing"] or report["unused"]:
            raise AssertionError(f"Incomplete fixture replay: {report}")
