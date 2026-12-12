from openhands.sdk.agent import Agent
from openhands.sdk.context.condenser import LLMSummarizingCondenser
from openhands.sdk.llm import LLM, RouterLLM
from openhands.sdk.llm.router.state import ModelRouterSelection
from openhands.sdk.settings.model import (
    LLMSummarizingCondenserSettings,
    OpenHandsAgentSettings,
)


def _router() -> RouterLLM:
    return RouterLLM(
        llms_for_routing={
            "alpha": LLM(model="openai/alpha", usage_id="alpha"),
            "beta": LLM(model="openai/beta", usage_id="beta"),
        },
        selection=ModelRouterSelection(mode="manual", manual_route_name="alpha"),
    )


def _condenser_agent() -> Agent:
    return OpenHandsAgentSettings(
        llm=_router(),
        tools=[],
        mcp_config={},
        condenser=LLMSummarizingCondenserSettings(),
    ).create_agent()


def test_routed_llm_survives_agent_roundtrip():
    restored = Agent.model_validate(_condenser_agent().model_dump(mode="json"))

    condenser = restored.condenser
    assert isinstance(condenser, LLMSummarizingCondenser)
    assert isinstance(condenser.llm, RouterLLM)
    assert set(condenser.llm.llms_for_routing) == {"alpha", "beta"}
    assert condenser.llm.usage_id == "condenser"
    assert condenser.llm.stream is False


def test_legacy_bare_router_condenser_llm_is_repaired():
    payload = _condenser_agent().model_dump(mode="json")
    payload["condenser"]["llm"] = {
        "model": "router",
        "usage_id": "condenser",
        "stream": False,
    }

    restored = Agent.model_validate(payload)

    condenser = restored.condenser
    assert isinstance(condenser, LLMSummarizingCondenser)
    assert isinstance(condenser.llm, RouterLLM)
    assert condenser.llm.llms_for_routing["alpha"].model == "openai/alpha"
    assert condenser.llm.usage_id == "condenser"


def test_single_profile_condenser_llm_is_unchanged():
    agent = OpenHandsAgentSettings(
        llm=LLM(model="openai/only", usage_id="default"),
        tools=[],
        mcp_config={},
        condenser=LLMSummarizingCondenserSettings(),
    ).create_agent()

    restored = Agent.model_validate(agent.model_dump(mode="json"))

    condenser = restored.condenser
    assert isinstance(condenser, LLMSummarizingCondenser)
    assert not isinstance(condenser.llm, RouterLLM)
    assert condenser.llm.model == "openai/only"
    assert condenser.llm.usage_id == "condenser"
