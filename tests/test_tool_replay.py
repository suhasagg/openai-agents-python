import pytest

from agents import function_tool
from agents.extensions.tool_replay import ToolFixture, ToolReplay


@pytest.mark.asyncio
async def test_replay_does_not_invoke_original():
    @function_tool
    def add(x: int, y: int) -> int:
        raise AssertionError("real tool must not run")

    replay = ToolReplay([
        ToolFixture("add", {"x": 1, "y": 2}, {"value": 3}),
        ToolFixture("add", {"x": 1, "y": 2}, {"value": 4}),
    ])
    wrapped = replay.wrap(add)
    assert wrapped is not add
    assert wrapped.params_json_schema == add.params_json_schema
    assert wrapped.needs_approval == add.needs_approval
    result = await wrapped.on_invoke_tool(None, '{"y":2,"x":1}')
    result["value"] = -1
    assert await wrapped.on_invoke_tool(None, '{"x":1,"y":2}') == {"value": 4}
    assert replay.report() == {"matched": 2, "missing": 0, "unused": 0}
    replay.assert_complete()


@pytest.mark.asyncio
async def test_missing_fixture_fails_without_running_tool():
    @function_tool
    def lookup(x: int) -> str:
        raise AssertionError("real tool must not run")

    replay = ToolReplay([ToolFixture("lookup", {"x": 1}, "one")])
    with pytest.raises(LookupError, match="No replay fixture"):
        await replay.wrap(lookup).on_invoke_tool(None, '{"x":2}')
    assert replay.report() == {"matched": 0, "missing": 1, "unused": 1}
    with pytest.raises(AssertionError, match="Incomplete"):
        replay.assert_complete()
