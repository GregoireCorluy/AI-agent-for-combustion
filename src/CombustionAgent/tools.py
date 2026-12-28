"""Extensible tool registry and initial CombustionAgent tools."""
from __future__ import annotations

import json
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field
from jsonschema import Draft202012Validator
from .agent_tool import AgentToolMechReduction
from .console import logger
from .mechanism_tools import MechanismInspector, MechanismNotFoundError
from .model_manager import ModelManager
from .output import show_debug
from .parameter_validation import ParameterValidator
from .parameters import InputParameters
from .state import AgentState


class ToolCall(BaseModel):
    action: Literal["tool_call", "final"]
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    response: str | None = None


class ToolArgumentError(Exception):
    """Invalid tool selection or arguments from the orchestrator."""


class UnknownToolError(ToolArgumentError):
    """The orchestrator selected a tool that is not registered."""


@dataclass
class RegisteredTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], AgentState], dict[str, Any]]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> RegisteredTool:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(
                f"Unknown tool {name!r}. Available tools: {sorted(self._tools)}"
            ) from None

    def descriptions(self) -> list[dict[str, Any]]:
        return [{"name": t.name, "description": t.description,
                 "parameters": t.parameters} for t in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]: # not clear what this is used for
        """ Invoke a registered tool by name, validating arguments against its schema."""
        tool = self.get(name)
        errors = sorted(
            Draft202012Validator(tool.parameters).iter_errors(arguments),
            key=lambda error: tuple(str(part) for part in error.path),
        )
        if errors:
            problems = []
            for error in errors[:5]:
                where = ".".join(str(part) for part in error.path) or "(root)"
                message = " ".join(error.message.split())
                if len(message) > 240:
                    message = message[:237] + "..."
                problems.append(f"{where}: {message}")

            expected = json.dumps(
                tool.parameters.get("properties", {}),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if len(expected) > 1200:
                expected = expected[:1197] + "..."
            required = tool.parameters.get("required", [])
            raise ToolArgumentError(
                f"Invalid arguments for {name}: {'; '.join(problems)}. "
                f"Expected properties: {expected}. Required: {required}."
            )
        return tool.handler(arguments, state)


def _json_from_reply(reply: str) -> dict[str, Any]:
    """Parse a JSON object from a model reply, tolerating a fenced response."""
    cleaned = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE) # strip code fences
    decoder = json.JSONDecoder()
    first: dict[str, Any] | None = None
    decision: dict[str, Any] | None = None
    start = 0
    while start < len(cleaned):
        if cleaned[start] != "{": # move till it detects the next opening brace of a JSON object
            start += 1
            continue
        try:
            value, length = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            start += 1
            continue
        if isinstance(value, dict):
            # Keep the last object with an "action": if reasoning text leaks into the reply, earlier
            # tool calls quoted in it come first and the actual decision comes last.
            if "action" in value:
                decision = value
            first = first or value
        start += length
    if decision is not None:
        return decision
    if first is not None:
        return first
    raise ValueError("Model response did not contain a valid JSON object")


def debug_enabled() -> bool:
    """Debug printing is on when COMBUSTION_DEBUG is set to 1/true/yes (or via main.py --debug)."""
    return os.environ.get("COMBUSTION_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


def _debug_panel(title: str, body: str, style: str) -> None:
    if debug_enabled():
        show_debug(body, title=title, style=style)


def _debug_llm_input(role: str, messages: list[dict[str, str]]) -> None:
    body = "\n\n".join(f"--- {m['role'].upper()} ---\n{m['content']}" for m in messages)
    _debug_panel(f"DEBUG {role}: input", body, "yellow")


def _debug_llm_reply(role: str, reply: str) -> None:
    # Printed before JSON parsing, so it is visible even when parsing fails.
    _debug_panel(f"DEBUG {role}: raw reply", reply, "magenta")


def _debug_llm_result(role: str, result: dict[str, Any]) -> None:
    summary = {key: result.get(key) for key in (
        "input_parameters", "validation_messages", "validation_errors",
        "missing_required_fields", "status")}
    _debug_panel(f"DEBUG {role}: after merge + validation",
                 json.dumps(summary, ensure_ascii=False, indent=2), "green")


def _json_safe(value: Any) -> Any:
    """Convert common NumPy and Path values from scientific metrics to JSON types."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


class CombustionTools:
    """Domain tool implementations, independent of the orchestration loop."""

    REQUIRED_FOR_DRGEP = ( # later add also for flamelet temperature
        "mechanism", "fuel", "pressure_start", "pressure_end", "pressure_unit",
        "temperature_autoignition_start", "temperature_autoignition_end",
        "temperature_unit", "equivalence_ratio_start", "equivalence_ratio_end",
        "target_species",
    )

    def __init__(self, models: ModelManager, database_path: str):
        self.models = models
        self.database_path = database_path
        self.validator = ParameterValidator(database_path)
        self.inspector = MechanismInspector()

    def register(self, registry: ToolRegistry) -> None:
        registry.register(RegisteredTool(
            name="retrieve_input_parameters",
            description=("Use ONLY for the user's initial case description, or when the user describes an "
                         "entirely new case. The fine-tuned extractor maps the latest user message to a "
                         "full InputParameters set (it infers swept ranges and species from the application). "
                         "Values already in the state are never overwritten; only empty fields are filled. "
                         "Then runs deterministic mechanism, unit, regime, fuel and species checks."),
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=self.retrieve_input_parameters,
        ))
        registry.register(RegisteredTool(
            name="modify_input_parameters",
            description=("Use for every follow-up once parameters exist: the user's answer to a "
                         "clarification question, added details, or corrections, and repairs requested by a "
                         "tool diagnostic. The editing model updates the existing InputParameters; "
                         "deterministic checks run afterward."),
            parameters={"type": "object", "properties": {
                "instruction": {"type": "string",
                                "description": ("What to change, including the user's information verbatim, "
                                                "e.g. 'User answered: pressure 10 to 20 bar'.")}},
                "required": ["instruction"], "additionalProperties": False},
            handler=self.modify_input_parameters,
        ))
        registry.register(RegisteredTool(
            name="Run_DRGEP",
            description=("Run mechanism reduction after all DRGEP-required inputs are present and valid. "
                         "The existing reduction workflow always runs three maximum IDT error levels: "
                         "5%, 10%, and 20%. The tool reports each mechanism and its measured metrics."),
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=self.run_drgep,
        ))
        registry.register(RegisteredTool(
            name="Ask_question_to_user",
            description=("Ask the user one concise clarification question. This ends the current turn; "
                         "the user's answer arrives as their next message."),
            parameters={"type": "object", "properties": {
                "question": {"type": "string"}}, "required": ["question"],
                "additionalProperties": False},
            handler=self.ask_question_to_user,
        ))

        registry.register(RegisteredTool(
            name="recommend_mechanism",
            description=("Record which reduced mechanism from reduction_results you recommend for the "
                         "user's application, with a short reason. Call it before the final response "
                         "that presents the recommendation; the user can later refer to it as 'recommended'."),
            parameters={"type": "object", "properties": {
                "mechanism": {"type": "string", "description": "Name exactly as in reduction_results."},
                "reason": {"type": "string", "description": "Why it fits the user's application best."}},
                "required": ["mechanism", "reason"], "additionalProperties": False},
            handler=self.recommend_mechanism,
        ))

        mechanism_name = {"type": "string", "description": (
            "A detailed mechanism name (e.g. 'gri30'), a reduced mechanism name as listed in "
            "reduction_results (e.g. '2026-12-17-ID001-gri30-error10'), or 'recommended'.")}
        registry.register(RegisteredTool(
            name="inspect_mechanism",
            description=("Read-only. Report the number of species and reactions of a detailed or reduced "
                         "mechanism. The full species and reaction lists are shown to the user directly."),
            parameters={"type": "object", "properties": {"mechanism": mechanism_name},
                        "required": ["mechanism"], "additionalProperties": False},
            handler=self.inspect_mechanism,
        ))
        registry.register(RegisteredTool(
            name="check_species_in_mechanism",
            description=("Read-only. Check whether species are present in a mechanism and in how many "
                         "reactions each takes part. Common names (e.g. 'formaldehyde') are accepted."),
            parameters={"type": "object", "properties": {
                "mechanism": mechanism_name,
                "species": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 20}},
                "required": ["mechanism", "species"], "additionalProperties": False},
            handler=self.check_species_in_mechanism,
        ))
        registry.register(RegisteredTool(
            name="compare_mechanisms",
            description=("Read-only. Compare a mechanism with a reference: species and reaction counts of "
                         "both, and the removed species and reactions. If reference is omitted, a reduced "
                         "mechanism is compared with the detailed mechanism it was reduced from. The full "
                         "lists are shown to the user directly."),
            parameters={"type": "object", "properties": {
                "mechanism": mechanism_name,
                "reference": {**mechanism_name, "description": "Optional reference mechanism; "
                              "defaults to the parent detailed mechanism. " + mechanism_name["description"]}},
                "required": ["mechanism"], "additionalProperties": False},
            handler=self.compare_mechanisms,
        ))

    # Mechanism inspection: an unknown name is an argument problem the orchestrator can fix.
    def _inspect(self, method, *args, state: AgentState) -> dict[str, Any]:
        try:
            return method(*args, recommended=state.recommended_mechanism)
        except MechanismNotFoundError as exc:
            raise ToolArgumentError(str(exc)) from None
        except Exception as exc:
            # Read-only tools: report the failure without putting the whole session in error status.
            logger.exception("Mechanism inspection failed")
            return {"error": f"{type(exc).__name__}: {exc}"}

    def inspect_mechanism(self, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        return self._inspect(self.inspector.inspect, arguments["mechanism"], state=state)

    def check_species_in_mechanism(self, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        return self._inspect(self.inspector.check_species, arguments["mechanism"], arguments["species"],
                             state=state)

    def compare_mechanisms(self, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        return self._inspect(self.inspector.compare, arguments["mechanism"], arguments.get("reference"),
                             state=state)

    @staticmethod
    def _merge(current: InputParameters, candidate: InputParameters) -> InputParameters:
        """Apply every non-null candidate value (used for explicit edits)."""
        data = current.model_dump()
        for field, value in candidate.model_dump().items():
            if value is not None:
                data[field] = value
        return InputParameters.model_validate(data)

    @staticmethod
    def _fill_missing(current: InputParameters, candidate: InputParameters) -> tuple[InputParameters, list[str]]:
        """Fill only fields that are still empty; return the fields the candidate wanted to change.

        The extractor infers a complete setup, so on a repeated call its guesses must not
        silently replace values established earlier in the conversation.
        """
        data = current.model_dump()
        kept: list[str] = []
        for field, value in candidate.model_dump().items():
            if value is None:
                continue
            if data[field] is None:
                data[field] = value
            elif data[field] != value:
                kept.append(field)
        return InputParameters.model_validate(data), kept

    def _validate_and_update(self, candidate: InputParameters, state: AgentState) -> dict[str, Any]:
        normalized, messages = self.validator.validate(candidate)
        state.input_parameters = normalized
        state.validation_messages = messages
        state.validation_errors = (self._consistency_errors(normalized)
                                   + self.validator.fuel_mechanism_conflicts(normalized))
        state.missing_required_fields = [
            field for field in self.REQUIRED_FOR_DRGEP
            if getattr(normalized, field) is None
        ]
        for field in ("fuel", "pressure_start", "temperature_autoignition_start", "equivalence_ratio_start"):
            if any(field in error for error in state.validation_errors) and field not in state.missing_required_fields:
                state.missing_required_fields.append(field)
        state.status = "ready" if not state.missing_required_fields and not state.validation_errors else "collecting_inputs"
        return {"input_parameters": normalized.model_dump(mode="json"),
                "validation_messages": messages,
                "validation_errors": state.validation_errors,
                "missing_required_fields": state.missing_required_fields,
                "status": state.status}

    @staticmethod
    def _consistency_errors(params: InputParameters) -> list[str]:
        errors: list[str] = []
        if params.fuel:
            fractions = [component.fraction for component in params.fuel]
            if any(value is None or value < 0 or value > 1 for value in fractions):
                errors.append("fuel fractions must all be present and between 0 and 1")
            elif abs(sum(fractions) - 1.0) > 1e-6:
                errors.append(f"fuel fractions must sum to 1 (got {sum(fractions):.6g})")
        ranges = [
            ("pressure_start", params.pressure_start, "pressure_end", params.pressure_end),
            ("temperature_autoignition_start", params.temperature_autoignition_start,
             "temperature_autoignition_end", params.temperature_autoignition_end),
            ("equivalence_ratio_start", params.equivalence_ratio_start,
             "equivalence_ratio_end", params.equivalence_ratio_end),
        ]
        for lower_name, lower, upper_name, upper in ranges:
            if lower is not None and upper is not None and lower > upper:
                errors.append(f"{lower_name} must be less than or equal to {upper_name}")
        if any(value is not None and value <= 0
               for value in (params.pressure_start, params.pressure_end)):
            errors.append("pressure_start and pressure_end must be positive")
        if any(value is not None and value <= 0 for value in (
                params.temperature_autoignition_start, params.temperature_autoignition_end)):
            errors.append("temperature_autoignition_start and temperature_autoignition_end must be positive")
        if ((params.equivalence_ratio_start is not None and params.equivalence_ratio_start <= 0)
                or (params.equivalence_ratio_end is not None and params.equivalence_ratio_end <= 0)):
            errors.append("equivalence_ratio_start and equivalence_ratio_end must be positive")
        return errors

    def retrieve_input_parameters(self, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        # Guard: the extractor sees only the latest user message and never overwrites values, so a
        # second call for the same message cannot change anything (it would only loop).
        already_ran = any(event.tool == "retrieve_input_parameters" and "error" not in event.result
                          for event in state.tool_history[state.turn_start:])
        if already_ran:
            raise ToolArgumentError(
                "retrieve_input_parameters already ran for the latest user message; calling it again "
                "cannot change the parameters. To fix validation errors or missing fields, call "
                "modify_input_parameters if the user already gave the information, otherwise ask the "
                "user with Ask_question_to_user.")
        spec = self.models.specs.get("parameter_extractor", {})
        prompt_path = spec.get("system_prompt_path")
        if prompt_path and Path(prompt_path).is_file():
            logger.info(f"Role parameter_extractor: using system prompt from {prompt_path}")
            # Exactly the fine-tuning format (fine-tuning/src/data.py): the saved, prepared system
            # prompt and the raw case description as the only user content. Anything added here
            # (conversation, current state, instructions) is input the adapter never saw.
            system_prompt = Path(prompt_path).read_text(encoding="utf-8").rstrip()
            prompt = state.user_message
        else:
            # No trained adapter: the base model needs the schema and explicit instructions.
            system_prompt = "You extract structured combustion simulation inputs."
            prompt = ("Extract only information explicitly present in the user's description. "
                      "Return exactly a JSON object with the single top-level key input_parameters. "
                      "Its value must follow this schema; use null for absent values. Do not infer "
                      "values or change units. If multiple fuel species are stated without fractions, "
                      "equal fractions may be used.\nSCHEMA:\n" + json.dumps(InputParameters.model_json_schema()) +
                      "\nDESCRIPTION:\n" + state.user_message)
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}]
        _debug_llm_input("parameter_extractor", messages)
        # Fine-tuning evaluation uses 512 new tokens; the completion is one compact JSON object.
        reply = self.models.generate("parameter_extractor", messages,
                                     max_new_tokens=1024, do_sample=False)
        _debug_llm_reply("parameter_extractor", reply)
        data = _json_from_reply(reply)
        candidate = InputParameters.model_validate(data.get("input_parameters", data))
        merged, kept = self._fill_missing(state.input_parameters, candidate)
        result = self._validate_and_update(merged, state)
        if kept:
            result["kept_existing_values"] = kept
            result["note"] = ("The extractor proposed different values for fields that were already set; "
                              "the existing values were kept. Use modify_input_parameters if the user "
                              "wants to change them.")
        _debug_llm_result("parameter_extractor", result)
        result["extractor_reply"] = reply
        return result

    def modify_input_parameters(self, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        instruction = arguments["instruction"]
        # Field descriptions only (no JSON-schema boilerplate), so the base model knows each field's meaning.
        fields = {name: field.description for name, field in InputParameters.model_fields.items()}
        # The last assistant question and user answer, so short answers like "10 bar" can be interpreted.
        recent = [m.model_dump() for m in state.conversation_history[-4:]]
        prompt = ("Update the CURRENT INPUT PARAMETERS only where the INSTRUCTION or the user's latest "
                  "message calls for a change. Copy every other field unchanged. Do not invent missing "
                  "values and do not convert units. Fuel is a list of {\"species\", \"fraction\"} with "
                  "mole fractions summing to 1. Return exactly one JSON object whose only top-level key is "
                  "input_parameters, containing the complete updated InputParameters object.\n"
                  "FIELDS:\n" + json.dumps(fields, ensure_ascii=False, indent=2) +
                  "\nCURRENT INPUT PARAMETERS:\n" + state.input_parameters.model_dump_json(indent=2) +
                  "\nRECENT CONVERSATION:\n" + json.dumps(recent, ensure_ascii=False, indent=2) +
                  "\nINSTRUCTION:\n" + instruction)
        messages = [{"role": "system", "content": "You precisely edit structured combustion parameters."},
                    {"role": "user", "content": prompt}]
        _debug_llm_input("parameter_editor", messages)
        reply = self.models.generate("parameter_editor", messages,
                                     max_new_tokens=2048, do_sample=False)
        _debug_llm_reply("parameter_editor", reply)
        data = _json_from_reply(reply)
        candidate = InputParameters.model_validate(data.get("input_parameters", data))
        result = self._validate_and_update(self._merge(state.input_parameters, candidate), state)
        _debug_llm_result("parameter_editor", result)
        result["editor_reply"] = reply
        return result

    @staticmethod
    def _load_metrics(mechanism_name: str) -> dict[str, Any]:
        path = Path("outputs/reduced_mechanisms/metrics") / f"{mechanism_name}-metrics.pkl"
        if not path.is_file():
            return {"mechanism": mechanism_name, "metrics_error": f"Metrics file not found: {path}"}
        with path.open("rb") as handle:
            metrics = pickle.load(handle)
        return _json_safe({"mechanism": mechanism_name, **metrics})

    def run_drgep(self, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        # Recheck even when the orchestrator says the state is ready.
        validation = self._validate_and_update(state.input_parameters, state)
        if validation["missing_required_fields"] or validation["validation_errors"]:
            return {"error": "DRGEP cannot run until required parameters are present and valid.", **validation}
        if state.results_match_parameters():
            # Guard: an identical rerun gives identical results and can take hours.
            state.status = "completed"
            return {"already_computed": True,
                    "note": ("DRGEP already ran with exactly these input parameters; its results are in "
                             "reduction_results. Do not call Run_DRGEP again: give the final response. "
                             "To rerun, the input parameters must change.")}
        state.status = "running"
        mechanism_names = AgentToolMechReduction().run_drgep(state.input_parameters)
        results = [self._load_metrics(name) for name in mechanism_names]
        state.reduction_results = results
        state.reduction_parameters = state.input_parameters.model_dump(mode="json")
        # No automatic ranking: the orchestrator recommends one for the user's application.
        state.recommended_mechanism = None
        state.status = "completed"
        return {"error_levels_percent": [5, 10, 20], "mechanisms": results,
                "note": "No mechanism is recommended yet; choose one with recommend_mechanism."}

    @staticmethod
    def recommend_mechanism(arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        names = [result.get("mechanism") for result in state.reduction_results if result.get("mechanism")]
        mechanism = arguments["mechanism"].strip()
        if not names:
            raise ToolArgumentError("No reduced mechanisms yet: run DRGEP first.")
        if mechanism not in names:
            raise ToolArgumentError(f"Unknown reduced mechanism {mechanism!r}; choose one of {names}.")
        state.recommended_mechanism = mechanism
        return {"recommended_mechanism": mechanism, "reason": arguments["reason"].strip()}

    @staticmethod
    def ask_question_to_user(arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        question = arguments["question"].strip()
        if not question:
            raise ValueError("Question cannot be empty")
        state.pending_question = question
        return {"question": question, "awaiting_user": True}
