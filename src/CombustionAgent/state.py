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
            summary["outcome"] = "completed; see reduction_results above"
        elif event.tool == "Ask_question_to_user":
            summary["question"] = result.get("question")
        elif event.tool in MECHANISM_TOOLS:
            # These results are already compact (counts, short lists); long lists went to the console.
            summary["result"] = {key: value for key, value in result.items() if key != "note"}
            summary["note"] = result.get("note")
        return summary

    def orchestrator_view(self) -> dict[str, Any]:
        """Return a compact, JSON-safe view for the orchestrator prompt."""
        return {
            "status": self.status,
            "latest_user_message": self.user_message,
            "input_parameters": self.input_parameters.model_dump(mode="json"),
            "missing_required_fields": self.missing_required_fields,
            "validation_messages": self.validation_messages[-12:],
            "validation_errors": self.validation_errors[-12:],
            "reduction_results": self.reduction_results,
            "recommended_mechanism": self.recommended_mechanism,
            "recent_conversation": [m.model_dump() for m in self.conversation_history[-8:]],
            "recent_tool_results": [self._compact_event(e) for e in self.tool_history[-5:]],
        }

    def recompute_status(self) -> None:
        if self.missing_required_fields or self.validation_errors:
            self.status = "collecting_inputs"
        else:
            self.status = "ready"
