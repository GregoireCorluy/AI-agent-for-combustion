"""Markdown summaries of the session state, shared by the resume message and the web side panel."""
from __future__ import annotations

from typing import Any

from .state import AgentState

STATUS_TEXT = {
    "collecting_inputs": "collecting inputs",
    "ready": "ready to run DRGEP",
    "running": "a DRGEP run was interrupted",
    "completed": "DRGEP completed",
    "error": "the last step ended with an error",
}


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


def parameter_rows(state: AgentState) -> list[tuple[str, str | None, tuple[str, ...]]]:
    """(label, formatted value or None, InputParameters fields behind it) for each displayed parameter."""
    params = state.input_parameters
    fuel = None
    if params.fuel:
        fuel = ", ".join(f"{c.species} ({number(c.fraction)})" if c.fraction is not None else str(c.species)
                         for c in params.fuel)
    return [
        ("Mechanism", params.mechanism, ("mechanism",)),
        ("Fuel", fuel, ("fuel",)),
        ("Application / regime",
         ", ".join(params.application_regime) if params.application_regime else None, ("application_regime",)),
        ("Pressure", value_range(params.pressure_start, params.pressure_end, params.pressure_unit),
         ("pressure_start", "pressure_end", "pressure_unit")),
        ("Autoignition temperature",
         value_range(params.temperature_autoignition_start, params.temperature_autoignition_end,
                     params.temperature_unit),
         ("temperature_autoignition_start", "temperature_autoignition_end", "temperature_unit")),
        ("Flamelet temperature",
         value_range(params.temperature_flamelet_start, params.temperature_flamelet_end, params.temperature_unit),
         ("temperature_flamelet_start", "temperature_flamelet_end")),
        ("Equivalence ratio", value_range(params.equivalence_ratio_start, params.equivalence_ratio_end, None),
         ("equivalence_ratio_start", "equivalence_ratio_end")),
        ("Target species", ", ".join(params.target_species) if params.target_species else None,
         ("target_species",)),
        ("Retained species", ", ".join(params.retained_species) if params.retained_species else None,
         ("retained_species",)),
    ]


def status_text(state: AgentState) -> str:
    return STATUS_TEXT.get(state.status, state.status)


def results_lines(state: AgentState) -> list[str]:
    """One Markdown bullet per reduced mechanism (empty list if DRGEP has not run)."""
    lines = []
    for result in state.reduction_results:
        mechanism = result.get("mechanism", "?")
        if "metrics_error" in result:
            lines.append(f"- `{mechanism}`: metrics unavailable ({result['metrics_error']})")
            continue
        details = []
        error = result.get("maximum_idt_error_percent")
        if isinstance(error, (int, float)):
            details.append(f"max IDT error {error:.1f}%")
        for label, kind in (("species", "species"), ("reactions", "reactions")):
            count, total = result.get(f"n_{kind}"), result.get(f"detailed_n_{kind}")
            percent = result.get(f"remaining_{kind}_percent")
            if isinstance(count, int) and isinstance(total, int):
                text = f"{count}/{total} {label}"
                if isinstance(percent, (int, float)):
                    text += f" ({percent:.1f}%)"
                details.append(text)
            elif isinstance(percent, (int, float)):
                details.append(f"{label} {percent:.1f}%")
        details = ", ".join(details)
        marker = " **(recommended)**" if mechanism == state.recommended_mechanism else ""
        lines.append(f"- `{mechanism}`: {details or 'no metrics'}{marker}")
    return lines


def side_panel_markdown(state: AgentState | None) -> str:
    """Compact, always-complete view of the current case for the web side panel."""
    if state is None:
        return "### Case parameters\n\n*Select or create a project.*"
    from .tools import CombustionTools  # local import: tools pulls in the heavy DRGEP modules

    missing = set(state.missing_required_fields) | {
        field for field in CombustionTools.REQUIRED_FOR_DRGEP if getattr(state.input_parameters, field) is None}
    lines = ["### Case parameters", f"**Status:** {status_text(state)}", "",
             "| Parameter | Value |", "|---|---|"]
    for label, value, fields in parameter_rows(state):
        if value:
            shown = value.replace("|", "\\|")
        elif missing.intersection(fields):
            shown = "**missing (required)**"
        else:
            shown = "–"
        lines.append(f"| {label} | {shown} |")
    if state.validation_errors:
        lines += ["", "**Validation errors**"] + [f"- {error}" for error in state.validation_errors]
    if state.pending_question:
        lines += ["", f"**Waiting for your answer:** {state.pending_question}"]
    results = results_lines(state)
    if results:
        lines += ["", "**DRGEP results**"]
        if not state.results_match_parameters():
            lines.append("*From earlier parameters: the parameters changed since this run.*")
        lines += results
    return "\n".join(lines)
