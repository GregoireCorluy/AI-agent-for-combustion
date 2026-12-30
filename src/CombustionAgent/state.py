"""Serializable session state shared with the orchestrator and tools."""
from typing import Any, Literal

from pydantic import BaseModel, Field

from .parameters import InputParameters

MECHANISM_TOOLS = {"inspect_mechanism", "check_species_in_mechanism", "compare_mechanisms"}


class ChatMessage(BaseModel):
    """ A single message in the conversation history, either from the user or the agent."""
    role: Literal["user", "assistant"]
    content: str


class ToolEvent(BaseModel):
    """A single tool invocation event, including the tool name, arguments, and result."""
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)


class AgentState(BaseModel):
    """Authoritative current task state; histories are supporting context."""

    project_id: str | None = None
    user_message: str = ""
    input_parameters: InputParameters = Field(default_factory=InputParameters)
    conversation_history: list[ChatMessage] = Field(default_factory=list)
    tool_history: list[ToolEvent] = Field(default_factory=list)
    validation_messages: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    missing_required_fields: list[str] = Field(default_factory=list)
    reduction_results: list[dict[str, Any]] = Field(default_factory=list)
    # Input parameters the current reduction_results were computed with (None: unknown/none).
    reduction_parameters: dict[str, Any] | None = None
    # Index in tool_history where the current user turn starts (tools called since the last message).
    turn_start: int = 0
    recommended_mechanism: str | None = None
    status: Literal["collecting_inputs", "ready", "running", "completed", "error"] = "collecting_inputs"
    pending_question: str | None = None

    @staticmethod
    def _compact_event(event: ToolEvent) -> dict[str, Any]:
        result = event.result
        summary: dict[str, Any] = {"tool": event.tool, "arguments": event.arguments}
        if "error" in result:
            summary["error"] = str(result["error"])[:500]
            if "retryable" in result:
                summary["retryable"] = bool(result["retryable"])
        elif event.tool in {"retrieve_input_parameters", "modify_input_parameters"}:
            summary["outcome"] = "parameters updated; see input_parameters and validation fields above"
            if result.get("kept_existing_values"):
                summary["kept_existing_values"] = result["kept_existing_values"]
                summary["note"] = result.get("note")
        elif event.tool == "Run_DRGEP":
            if result.get("already_computed"):
                summary["outcome"] = "not rerun: results for these exact parameters already exist"
            else:
                summary["outcome"] = "completed; see reduction_results above"
            if result.get("note"):
                summary["note"] = result["note"]
        elif event.tool == "Ask_question_to_user":
            summary["question"] = result.get("question")
        elif event.tool == "recommend_mechanism":
            summary["result"] = result
        elif event.tool in MECHANISM_TOOLS:
            # These results are already compact (counts, short lists); long lists went to the console.
            summary["result"] = {key: value for key, value in result.items() if key != "note"}
            summary["note"] = result.get("note")
        return summary

    def results_match_parameters(self) -> bool:
        """True if reduction_results were computed with exactly the current input parameters."""
        return bool(self.reduction_results) and self.reduction_parameters == self.input_parameters.model_dump(mode="json")

    def orchestrator_view(self) -> dict[str, Any]:
        """Return a compact, JSON-safe view for the orchestrator prompt."""
        turn_start = min(self.turn_start, len(self.tool_history))
        return {
            "status": self.status,
            "latest_user_message": self.user_message,
            "input_parameters": self.input_parameters.model_dump(mode="json"),
            "missing_required_fields": self.missing_required_fields,
            "validation_messages": self.validation_messages[-12:],
            "validation_errors": self.validation_errors[-12:],
            "reduction_results": self.reduction_results,
            "results_match_current_parameters": self.results_match_parameters(),
            "recommended_mechanism": self.recommended_mechanism,
            "recent_conversation": [m.model_dump() for m in self.conversation_history[-8:]],
            # Tools called before the latest user message (context only).
            "earlier_tool_results": [self._compact_event(e) for e in self.tool_history[:turn_start][-3:]],
            # Tools already called for the latest user message, in order: do not repeat what is done.
            "this_turn_actions": [self._compact_event(e) for e in self.tool_history[turn_start:]],
        }

    def recompute_status(self) -> None:
        if self.missing_required_fields or self.validation_errors:
            self.status = "collecting_inputs"
        else:
            self.status = "ready"
