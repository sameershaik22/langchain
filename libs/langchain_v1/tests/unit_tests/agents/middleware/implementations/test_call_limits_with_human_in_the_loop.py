"""Regression tests for call limits across human-in-the-loop resumes."""

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


class FakeModel(GenericFakeChatModel):
    """Fake chat model that accepts tool binding without modifying responses."""

    def bind_tools(self, tools, **kwargs):
        return self


def _model_with_three_email_calls() -> FakeModel:
    return FakeModel(
        messages=iter(
            [
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": "send_email",
                            "args": {"to": f"user{i}@example.com"},
                            "id": f"call_{i}",
                        }
                    ],
                )
                for i in range(3)
            ]
            + [AIMessage("Done.")],
        )
    )


def _approve_all_interrupts(agent):
    config = {"configurable": {"thread_id": "call-limit-hitl"}}
    result = agent.invoke(
        {"messages": [("user", "Email three users")]},
        config,
    )
    while result.get("__interrupt__"):
        result = agent.invoke(
            Command(resume={"decisions": [{"type": "approve"}]}),
            config,
        )
    return result


def test_tool_call_run_limit_is_preserved_across_hitl_resumes() -> None:
    """Approving an interrupt must not reset the tool-call run limit."""
    sent: list[str] = []

    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return f"Sent to {to}"

    agent = create_agent(
        _model_with_three_email_calls(),
        tools=[send_email],
        middleware=[
            HumanInTheLoopMiddleware(interrupt_on={"send_email": True}),
            ToolCallLimitMiddleware(tool_name="send_email", run_limit=1),
        ],
        checkpointer=InMemorySaver(),
    )

    _approve_all_interrupts(agent)

    assert sent == ["user0@example.com"]


def test_model_call_run_limit_is_preserved_across_hitl_resumes() -> None:
    """Approving interrupts must not reset the model-call run limit."""
    sent: list[str] = []

    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return f"Sent to {to}"

    agent = create_agent(
        _model_with_three_email_calls(),
        tools=[send_email],
        middleware=[
            HumanInTheLoopMiddleware(interrupt_on={"send_email": True}),
            ModelCallLimitMiddleware(run_limit=2),
        ],
        checkpointer=InMemorySaver(),
    )

    _approve_all_interrupts(agent)

    assert sent == ["user0@example.com", "user1@example.com"]
