"""Tool-using conversational orchestrator for combustion mechanism reduction."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import questionary

from .console import logger
from .model_manager import ModelManager
from .output import show_message, show_status
from .project_manager import ProjectManager
from .state import AgentState, ChatMessage, ToolEvent
from .tools import (
    CombustionTools,
    ToolArgumentError,
    ToolCall,
    ToolRegistry,
    _debug_llm_reply,
    _json_from_reply,
)


ORCHESTRATOR_SYSTEM_PROMPT = """You are the orchestrator for a combustion mechanism reduction assistant.
Choose the next action from the registered tools, or provide a user-facing final response.
Use tools for parameter extraction, parameter updates, deterministic validation, and DRGEP.
Never invent input values, mechanism names, tool results, or scientific metrics. Ask the user
for any missing or unclear input before calling Run_DRGEP. Do not call Run_DRGEP until the
state says it is ready and missing_required_fields is empty. The DRGEP tool always runs three
maximum ignition-delay error levels: 5%, 10%, and 20%. Once the tool returns results, recommend
the best candidate using the measured metrics and explain the trade-off. With no selection
criteria supplied, the tool's ranking rule favors lowest IDT error, then smaller species and
reaction percentages.
Parameter tools: call retrieve_input_parameters only for the user's initial case description,
or when the user describes an entirely different case. For every follow-up (answers to your
questions, added details, corrections) call modify_input_parameters, and write its instruction
so that it contains the user's information verbatim (e.g. "User answered: 10 to 20 bar").
Keep questions concise and ask only what is needed to continue.
When a validation message lists similar species (possible typo), ask the user whether they meant
one of them; never apply a suggestion yourself.
Mechanism tools: use inspect_mechanism, check_species_in_mechanism and compare_mechanisms to
answer questions about a detailed or reduced mechanism (size, species present, what a reduction
removed). They are read-only and never change the input parameters, so do not call the parameter
tools for such questions. Name reduced mechanisms as in reduction_results, or use "recommended".
Their full species and reaction lists are already shown to the user: in your final response give
the counts and key findings, and do not repeat the full lists.
If a tool returns an error with retryable=true, correct the call and retry once; if it fails
again, ask the user for clarification or provide a final response instead of repeating it.

Return exactly one JSON object in one of these forms:
{"action":"tool_call","tool":"registered_tool_name","arguments":{...}}
{"action":"final","response":"user-facing message"}
"""

# Token budget of one orchestrator step, thinking included. Too small and the model is cut off
# while still reasoning (the step is then retried without thinking).
ORCHESTRATOR_MAX_NEW_TOKENS = int(os.environ.get("COMBUSTION_ORCHESTRATOR_MAX_TOKENS", "4096"))

DEFAULT_DATABASE_PATH = "data/database/mechanisms.json"

def default_database_path() -> str:
    return os.environ.get("COMBUSTION_DATABASE_PATH", DEFAULT_DATABASE_PATH)


def default_model_specs() -> dict[str, dict[str, Any]]:
    """Role configuration; environment variables allow replacing or extending models."""
    orchestrator = os.environ.get("COMBUSTION_ORCHESTRATOR_MODEL", "models/Qwen3.8-27B") #reset to Qwen3.8-27B when available, small works well for testing (Qwen3.5-4B)
    extractor = os.environ.get("COMBUSTION_EXTRACTOR_MODEL", "models/Qwen3-8B")
    adapter = os.environ.get("COMBUSTION_EXTRACTOR_ADAPTER")
    if not adapter:
        latest = Path("fine-tuning/outputs/qwen3-8b-qlora/latest_run.json")
        if latest.is_file():
            try:
                run_name = json.loads(latest.read_text(encoding="utf-8"))["run_name"]
                candidate = Path("fine-tuning/outputs/qwen3-8b-qlora/runs") / run_name / "adapter"
                if candidate.is_dir():
                    adapter = str(candidate)
            except (OSError, KeyError, json.JSONDecodeError):
                logger.warning("Could not resolve the latest parameter-extractor adapter")
    if not adapter:
        logger.warning(
            "No QLoRA adapter was found for the parameter extractor; the configured base model "
            "will be used. Set COMBUSTION_EXTRACTOR_ADAPTER to a trained adapter directory."
        )
    extractor_system_prompt = None
    if adapter:
        saved_prompt = Path(adapter) / "system_prompt.txt"
        if saved_prompt.is_file():
            extractor_system_prompt = str(saved_prompt)
    specs: dict[str, dict[str, Any]] = {
        # "multimodal" is detected from the model config; add "multimodal": True/False to force it.
        "orchestrator": {"model": orchestrator, "quantization": "4bit", "compute_dtype": "bfloat16"},
        "parameter_extractor": {"model": extractor, "adapter": adapter,
                                "system_prompt_path": extractor_system_prompt,
                                "quantization": "4bit", "compute_dtype": "bfloat16"},
        # The editor shares the extractor's loaded weights but runs with the QLoRA adapter
        # disabled: the adapter was trained only to map a fresh description to parameters,
        # not to apply edits. COMBUSTION_EDITOR_MODEL replaces this with a separate model.
        "parameter_editor": {"alias_of": "parameter_extractor", "disable_adapter": True},
    }
    editor = os.environ.get("COMBUSTION_EDITOR_MODEL")
    if editor:
        specs["parameter_editor"] = {"model": editor, "quantization": "4bit",
                                     "compute_dtype": "bfloat16"}
    return specs


class Agent:
    """A bounded tool loop.

    Interface-independent session API, used by the terminal (main) and the web UI (scripts/web.py):
        open_project(project_id, new_project)  load a project and show its opening message
        handle_message(text)                   run one user turn
        close_session()                        save a consistent state when leaving
    Everything shown to the user goes through output.emit, so the interface decides how to display it.
    """

    def __init__(self, model_name: str | None = None, model_opening_message: str = "",
                 model_opening_message_criteria: str = "", model_opening_message_iteration: str = "",
                 database_path: str | None = None,
                 project_path: str = "projects/", model_specs: dict[str, dict[str, Any]] | None = None,
                 max_tool_steps: int = 12):
        self.database_path = database_path or default_database_path()
        self.max_tool_steps = max_tool_steps
        specs = model_specs or default_model_specs()
        if model_name:
            specs = {**specs, "orchestrator": {**specs.get("orchestrator", {}), "model": model_name}}
        # Eager loading makes resource use and startup failures visible before a conversation begins.
        self.model_manager = ModelManager(specs)
        self.project_manager = ProjectManager(project_path)
        self.registry = ToolRegistry()
        CombustionTools(self.model_manager, self.database_path).register(self.registry)
        self.opening_message = model_opening_message or (
            "Describe the combustion simulation or mechanism reduction you want to perform."
        )
        self.state: AgentState | None = None

    # ------------------------------------------------------------------ session API

    def open_project(self, project_id: str, new_project: bool = False, announce: bool = True) -> AgentState:
        """Make project_id the active project and load its saved state.

        With announce=True, show the opening message: a summary of the saved work for a resumed
        project, otherwise the default opening message. announce=False only reactivates the
        project (the web UI uses it when several browser tabs share one agent).
        """
        self.close_session()
        self.project_manager.open_project(project_id)
        state = self._load_state(project_id, new_project)
        self.state = state
        if not announce:
            return state
        if not new_project and self._has_saved_work(state):
            # Resumed project: open with a summary built from the saved state (no LLM call,
            # so it only reports what was actually saved).
            summary = self._resume_summary(state)
            self._show(summary, title="Agent - previous session")
            state.conversation_history.append(ChatMessage(role="assistant", content=summary))
            self._save_state(state)
        else:
            # New project, or a resumed one where the user never wrote anything (e.g. quit right
            # after the opening message): always show the opening message, but store it only once.
            self._show(self.opening_message)
            history = state.conversation_history
            if not history or history[-1].content != self.opening_message:
                history.append(ChatMessage(role="assistant", content=self.opening_message))
                self._save_state(state)
        return state

    def handle_message(self, text: str) -> None:
        """Run one user turn on the active project; outputs are emitted as they happen."""
        state = self.state
        if state is None:
            raise RuntimeError("No project is open: call open_project first.")
        state.user_message = text.strip()
        state.pending_question = None  # any open question is answered by this message
        state.conversation_history.append(ChatMessage(role="user", content=state.user_message))
        self._save_state(state)
        self._run_turn(state)

    def close_session(self) -> None:
        """Leave the active project in a consistent saved state."""
        state = self.state
        if state is not None and state.status == "running":
            # Interrupted during DRGEP: no results were recorded.
            state.recompute_status()
            self._save_state(state)

    # ------------------------------------------------------------------ terminal interface

    def main(self) -> None:
        """Command-line interface: project menu, then a prompt loop until exit/quit/Ctrl+C."""
        try:
            project_id, new_project = self.project_manager.select_project()
            if not project_id:
                return
            self.open_project(project_id, new_project)
            while True:
                user_input = questionary.text("You:").ask()
                if user_input is None or user_input.strip().lower() in {"exit", "quit"}:
                    break
                self.handle_message(user_input)
        except KeyboardInterrupt:
            show_status("\nConversation interrupted.", style="yellow")
        finally:
            self.close_session()
            self.model_manager.unload_model()

    def _normalize_decision(self, data: dict[str, Any]) -> dict[str, Any]:
        """Repair common format slips of small orchestrator models before validation.

        e.g. {"action": "Ask_question_to_user", "question": "..."} becomes
        {"action": "tool_call", "tool": "Ask_question_to_user", "arguments": {"question": "..."}}.
        """
        data = dict(data)
        tool_names = {tool["name"] for tool in self.registry.descriptions()}
        action = data.get("action")
        if action in tool_names:
            # Tool name placed in "action"; arguments may be nested or at the top level.
            extra = {key: value for key, value in data.items()
                     if key not in {"action", "tool", "arguments", "response"}}
            data = {"action": "tool_call", "tool": action,
                    "arguments": data.get("arguments") or extra}
        elif action is None:
            if data.get("tool") in tool_names:
                data["action"] = "tool_call"
            elif "response" in data:
                data["action"] = "final"
        if data.get("action") == "tool_call" and not data.get("tool") and data.get("name") in tool_names:
            data["tool"] = data.pop("name")
        if data.get("action") != action:
            logger.info("Normalized orchestrator decision: action %r -> %r (tool %r)",
                        action, data.get("action"), data.get("tool"))
        return data

    def _run_turn(self, state: AgentState) -> None:
        last_failed_call: tuple[str, str] | None = None
        consecutive_identical_failures = 0
        format_feedback: str | None = None
        format_failures = 0
        use_thinking = True
        for step in range(self.max_tool_steps):
            reply = self.model_manager.generate(
                "orchestrator", self._orchestrator_messages(state, format_feedback),
                max_new_tokens=ORCHESTRATOR_MAX_NEW_TOKENS, do_sample=False, enable_thinking=use_thinking,
            )
            _debug_llm_reply("orchestrator", reply or "(empty: reasoning cut off by the token limit)")
            format_feedback = None
            try:
                decision = ToolCall.model_validate(self._normalize_decision(_json_from_reply(reply)))
                use_thinking = True
            except Exception as exc:
                format_failures += 1
                logger.warning("Could not parse orchestrator response (attempt %d): %s\nReply: %s",
                               format_failures, exc, reply[:1000])
                if format_failures < 3 and not reply:
                    # Reasoning ran out of tokens before any answer: retry this step without thinking.
                    use_thinking = False
                    format_feedback = (
                        "Your previous reply was cut off before you answered. Reply now with only the "
                        "JSON object for the next action, based on the CURRENT STATE."
                    )
                    continue
                if format_failures < 3:
                    # Show the model its mistake and let it try again within this turn.
                    format_feedback = (
                        f"Your previous reply was rejected: {' '.join(str(exc).split())[:500]}\n"
                        "Reply again with exactly one JSON object, either "
                        '{"action":"tool_call","tool":"<registered tool name>","arguments":{...}} or '
                        '{"action":"final","response":"<message>"}. '
                        'The value of "action" must be "tool_call" or "final", never a tool name.'
                    )
                    continue
                self._show(f"I could not interpret my next action safely ({exc}). Please rephrase your request.")
                state.status = "error"
                self._save_state(state)
                return

            if decision.action == "final":
                answer = (decision.response or "I could not complete the request.").strip()
                self._show(answer)
                state.conversation_history.append(ChatMessage(role="assistant", content=answer))
                self._save_state(state)
                return
            if decision.action != "tool_call" or not decision.tool:
                self._show("I could not determine a valid next step. Please clarify the request.")
                state.status = "error"
                self._save_state(state)
                return

            call_signature = (
                decision.tool,
                json.dumps(decision.arguments, sort_keys=True, separators=(",", ":")),
            )
            tool = None
            try:
                tool = self.registry.get(decision.tool)
                show_status(f"Running {tool.name}...")
                result = self.registry.call(decision.tool, decision.arguments, state)
                last_failed_call = None
                consecutive_identical_failures = 0
            except ToolArgumentError as exc:
                result = {"error": str(exc), "retryable": True}
                if call_signature == last_failed_call:
                    consecutive_identical_failures += 1
                else:
                    last_failed_call = call_signature
                    consecutive_identical_failures = 1
            except Exception as exc:
                logger.exception("Tool %s failed", decision.tool)
                result = {"error": f"{type(exc).__name__}: {exc}"}
                state.status = "error"
                last_failed_call = None
                consecutive_identical_failures = 0
            state.tool_history.append(ToolEvent(
                tool=decision.tool, arguments=decision.arguments, result=result
            ))
            self._save_state(state)

            if consecutive_identical_failures >= 2:
                message = (
                    "That tool call failed twice with the same error. Please clarify the "
                    "request or provide the missing details."
                )
                self._show(message)
                state.conversation_history.append(ChatMessage(role="assistant", content=message))
                self._save_state(state)
                return

            if tool is not None and tool.name == "Ask_question_to_user" and "question" in result:
                # The question ends the turn; the user's next message is the answer
                # (state.pending_question stays set until then).
                self._show(result["question"])
                state.conversation_history.append(ChatMessage(role="assistant", content=result["question"]))
                self._save_state(state)
                return
        else:
            message = "I reached the action limit for this turn. Please tell me how you would like to continue."
            self._show(message)
            state.conversation_history.append(ChatMessage(role="assistant", content=message))
            self._save_state(state)

    def _orchestrator_messages(self, state: AgentState,
                               format_feedback: str | None = None) -> list[dict[str, str]]:
        system = ORCHESTRATOR_SYSTEM_PROMPT + "\nAVAILABLE TOOLS:\n" + json.dumps(
            self.registry.descriptions(), ensure_ascii=False, indent=2
        ) + "\nCURRENT STATE (authoritative):\n" + json.dumps(
            state.orchestrator_view(), ensure_ascii=False, indent=2
        )
        messages = [{"role": "system", "content": system}]
        # State already contains compact recent history and latest tool outcomes.
        for message in state.conversation_history[-8:]:
            messages.append({"role": message.role, "content": message.content})
        messages.append({"role": "user", "content": "Choose the next tool or final response for the current task."})
        if format_feedback:
            messages[-1]["content"] += "\n" + format_feedback
        return messages

    def _load_state(self, project_id: str, new_project: bool) -> AgentState:
        """ Load the agent state from the project directory, or initialize a new state if none exists."""
        path = Path(self.project_manager.selected_project_path) / "session_state.json"
        if path.is_file():
            state = AgentState.model_validate_json(path.read_text(encoding="utf-8"))
            state.project_id = project_id
            if state.status == "running":
                state.recompute_status()
                state.validation_messages.append(
                    "The previous DRGEP run was interrupted before it finished and "
                    "recorded no results. Only start it again if the user asks."
                )
            return state
        state = AgentState(project_id=project_id)
        if not new_project:
            summaries = self.project_manager.get_previous_summaries()
            if summaries:
                saved = summaries[-1].get("input_parameters") or {}
                state.input_parameters = state.input_parameters.model_validate(saved)
                state.missing_required_fields = [
                    field for field in CombustionTools.REQUIRED_FOR_DRGEP
                    if getattr(state.input_parameters, field) is None
                ]
                state.status = "ready" if not state.missing_required_fields else "collecting_inputs"
                # main() shows the resume summary, which covers these restored parameters.
        return state

    @staticmethod
    def _has_saved_work(state: AgentState) -> bool:
        """True if a resumed project contains anything beyond the default opening message."""
        has_parameters = any(value is not None for value in state.input_parameters.model_dump().values())
        has_user_messages = any(message.role == "user" for message in state.conversation_history)
        return has_parameters or has_user_messages or bool(state.reduction_results)

    def _resume_summary(self, state: AgentState) -> str:
        """Markdown summary of a resumed project, built only from the saved state."""
        params = state.input_parameters

        def number(value: Any) -> str:
            return f"{value:g}" if isinstance(value, (int, float)) else str(value)

        def value_range(start: Any, end: Any, unit: str | None) -> str | None:
            if start is None and end is None:
                return None
            if start is None or end is None or start == end:
                text = number(start if start is not None else end)
            else:
                text = f"{number(start)} to {number(end)}"
            return f"{text} {unit}" if unit else text

        name = self.project_manager.get_project_name()
        lines = [f"**Welcome back{' to project *' + name + '*' if name else ''}.** "
                 "Here is where we left off."]

        rows = [
            ("Mechanism", params.mechanism),
            ("Fuel", ", ".join(f"{c.species} ({number(c.fraction)})" if c.fraction is not None else str(c.species)
                               for c in params.fuel) if params.fuel else None),
            ("Application / regime", ", ".join(params.application_regime) if params.application_regime else None),
            ("Pressure", value_range(params.pressure_start, params.pressure_end, params.pressure_unit)),
            ("Autoignition temperature", value_range(params.temperature_autoignition_start,
                                                     params.temperature_autoignition_end, params.temperature_unit)),
            ("Flamelet temperature", value_range(params.temperature_flamelet_start,
                                                 params.temperature_flamelet_end, params.temperature_unit)),
            ("Equivalence ratio", value_range(params.equivalence_ratio_start, params.equivalence_ratio_end, None)),
            ("Target species", ", ".join(params.target_species) if params.target_species else None),
            ("Retained species", ", ".join(params.retained_species) if params.retained_species else None),
        ]
        known = [f"- **{label}:** {value}" for label, value in rows if value]
        lines.append("\n**Input parameters**\n" + ("\n".join(known) if known else "- none set yet"))

        status = {
            "collecting_inputs": "collecting inputs",
            "ready": "ready to run DRGEP",
            "running": "a DRGEP run was interrupted",
            "completed": "DRGEP completed",
            "error": "the last step ended with an error",
        }.get(state.status, state.status)
        status_lines = [f"**Status:** {status}"]
        if state.missing_required_fields:
            status_lines.append("Still missing: " + ", ".join(f"`{f}`" for f in state.missing_required_fields))
        if state.validation_errors:
            status_lines.append("Validation errors:\n" + "\n".join(f"- {e}" for e in state.validation_errors))
        lines.append("\n" + "\n\n".join(status_lines))

        if state.reduction_results:
            result_lines = ["**DRGEP results**"]
            for result in state.reduction_results:
                mechanism = result.get("mechanism", "?")
                if "metrics_error" in result:
                    result_lines.append(f"- `{mechanism}`: metrics unavailable ({result['metrics_error']})")
                    continue
                metrics = [(label, result.get(key)) for label, key in (
                    ("max IDT error", "maximum_idt_error_percent"),
                    ("species", "remaining_species_percent"),
                    ("reactions", "remaining_reactions_percent"))]
                details = ", ".join(f"{label} {value:.1f}%" for label, value in metrics
                                    if isinstance(value, (int, float)))
                marker = " **(recommended)**" if mechanism == state.recommended_mechanism else ""
                result_lines.append(f"- `{mechanism}`: {details or 'no metrics'}{marker}")
            lines.append("\n" + "\n".join(result_lines))

        if state.pending_question:
            lines.append(f"\n**Unanswered question from last time:** {state.pending_question}")

        if state.status == "completed":
            next_step = "You can compare the mechanisms, change parameters and rerun DRGEP, or describe a new case."
        elif state.status == "ready":
            next_step = "You can run DRGEP, change parameters, or describe a new case."
        else:
            next_step = "Please provide the missing information, correct the parameters, or describe a new case."
        lines.append("\n" + next_step)
        return "\n".join(lines)

    def _save_state(self, state: AgentState) -> None:
        if self.project_manager.selected_project_path is None:
            return
        path = Path(self.project_manager.selected_project_path) / "session_state.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def _show(message: str, title: str = "Agent") -> None:
        show_message(message, title=title)
