# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

CombustionAgent: a conversational LLM agent that turns a natural-language description of a combustion case into structured `InputParameters`, validates them deterministically, and runs DRGEP mechanism reduction (via a vendored, modified `pymars`) on detailed Cantera mechanisms. Models run locally through Hugging Face `transformers` (4-bit bitsandbytes, CUDA). A separate `fine-tuning/` subproject trains the QLoRA parameter-extractor adapter used by the agent.

## Setup and running

- Install the package in editable mode from the repo root: `pip install -e .` (packages `CombustionAgent` and `pymars` live under `src/`).
- `requirements.txt` is a UTF-16 encoded `pip freeze` with CUDA torch (`+cu121`); it does not list everything imported (e.g. `peft`, `jsonschema`). Fine-tuning extras are in `fine-tuning/requirements_finetuning.txt`.
- **Run everything from the repo root**: code uses CWD-relative paths (`data/detailed_mechanisms/`, `outputs/reduced_mechanisms/`, `temp/`, `projects/`, `models/`, `fine-tuning/outputs/...`).
- Start the agent: `python scripts/main.py [--orchestrator-model ID] [--database PATH] [--projects DIR]`
- Web interface (Gradio, private): `python scripts/web.py [--port 7860] [same options]`. Binds to 127.0.0.1 only (reach it via `ssh -L 7860:localhost:7860 ...`), no share link, analytics off, repo files blocked from serving; optional login via `COMBUSTION_WEB_PASSWORD` / `COMBUSTION_WEB_USER`.
- Environment overrides (see `default_model_specs` in `src/CombustionAgent/agent.py`): `COMBUSTION_ORCHESTRATOR_MODEL` (default `Qwen/Qwen3.8-27B`), `COMBUSTION_EXTRACTOR_MODEL` (default `models/Qwen3-8B`), `COMBUSTION_EXTRACTOR_ADAPTER`, `COMBUSTION_EDITOR_MODEL`, `COMBUSTION_DATABASE_PATH`.
- There is no test suite, linter or CI. Files in `scripts/*_test.py` are ad-hoc scripts run directly (e.g. `python scripts/mechanism_test.py` runs a real DRGEP reduction; `python scripts/database_test.py` exercises database matching).

## Agent architecture (`src/CombustionAgent/`)

- `output.py` — output channel: the agent and tools never print, they call `show_message`/`show_panel`/`show_status`/`show_debug` (`emit`). The default sink prints rich panels to the terminal; `scripts/web.py` installs a sink that streams outputs into the browser chat. New user-visible output must go through it.
- `state_summary.py` — Markdown views of `AgentState` shared by the resume message (`Agent._resume_summary`) and the web side panel (`side_panel_markdown`, read-only, refreshed with every streamed output).
- `agent.py` — `Agent`: a bounded tool loop (`max_tool_steps=12` per user turn). Each step the orchestrator LLM gets a system prompt + tool descriptions + `state.orchestrator_view()` and must return a single JSON object: `{"action":"tool_call",...}` or `{"action":"final",...}`, parsed by `_json_from_reply` (strips `<think>` and code fences). Identical failing tool calls twice in a row abort the turn. Session API shared by both interfaces: `open_project(project_id, new_project)`, `handle_message(text)`, `close_session()`; `main()` is the terminal loop on top of it. `Ask_question_to_user` ends the turn (the answer is the user's next message).
- `tools.py` — `ToolRegistry` (JSON-schema-validated arguments; invalid args raise `ToolArgumentError`, returned to the model as `retryable`) and `CombustionTools`, which registers: `retrieve_input_parameters`, `modify_input_parameters`, `Run_DRGEP`, `Ask_question_to_user`, and the read-only `inspect_mechanism`, `check_species_in_mechanism`, `compare_mechanisms` (implemented in `mechanism_tools.py`: full lists are printed to the console for the user, only counts/short lists go back to the orchestrator; their compact results are kept by `state._compact_event` via `MECHANISM_TOOLS`). New tools are added in `CombustionTools.register`. `REQUIRED_FOR_DRGEP` gates the reduction; `run_drgep` re-validates before running and ranks results by IDT error, then species %, then reactions %. It refuses an identical rerun (returns `already_computed`) when `reduction_parameters` equals the current parameters.
- `model_loading.py` — model-class choice shared by the agent and `fine-tuning/src/model.py` (`load_pretrained_model`, `is_multimodal`, `adapter_base_model`, `same_model`). Multimodal checkpoints are always loaded with their multimodal class, even for text-only use, so adapter layer names match between training and inference; a mismatch would make PEFT silently skip the adapter. `ModelManager` refuses an adapter whose `adapter_config.json` base model differs from the role's model.
- `model_manager.py` — `ModelManager` maps **roles** (`orchestrator`, `parameter_extractor`, `parameter_editor`) to model specs; all roles load eagerly at startup. A spec can be `{"alias_of": other_role}`; with `"disable_adapter": True` the alias runs on the base weights via PEFT's `disable_adapter()` (the editor aliases the extractor this way, so no second model copy is loaded). Multimodal checkpoints (Qwen3.8 / `qwen3_5` model type) use `AutoProcessor` + `AutoModelForMultimodalLM`. PEFT adapters are attached if `adapter` is set.
- Extractor adapter resolution (`COMBUSTION_EXTRACTOR_ADAPTER`, default `none` in `default_model_specs`): `none`/off/false/0 runs the base weights with the generic schema prompt; `auto` (or empty) picks the latest run in any `fine-tuning/outputs/*/latest_run.json` whose adapter was trained on the extractor model (`latest_adapter_for`); a directory uses that adapter. The adapter's `system_prompt.txt` becomes the extractor system prompt. With an adapter, `retrieve_input_parameters` must send exactly the training format (that system prompt + the raw user description, nothing else; see `fine-tuning/src/data.py`). It only fills empty fields; follow-ups and corrections go through `modify_input_parameters` (the editor).
- `parameters.py` — `InputParameters` pydantic schema. **This schema is shared with fine-tuning** (imported by `fine-tuning/src`); changing fields affects the training data format and the trained adapter.
- `parameter_validation.py` — `ParameterValidator.validate`: deterministic pipeline (mechanism-name match, application-regime match against the database, unit conversion, fuel/species name standardization, species existence check via Cantera, default retained species). LLM output is always passed through this. Mechanism names and fuels are checked against the files in `data/detailed_mechanisms/`, not the database (the database is only used for application-regime keywords): `match_mechanism` requires a distinctive word (author/name) and returns candidates instead of guessing when ambiguous; fuels go through `SPECIES_ALIASES` (name -> formula), then an exact case-insensitive check against the mechanism species (species lists are cached per file). A fuel missing from the selected mechanism is kept and reported by `fuel_mechanism_conflicts` as a validation error, which blocks DRGEP until the user changes the fuel or the mechanism.
- `database.py` — `MechanismDatabase` over `data/database/*.json` (generated from the `.xlsx` by `scripts/database_transform_xlsx_to_json.py`).
- `state.py` — `AgentState`, persisted atomically to `projects/<project>/session_state.json` after every step; `orchestrator_view` splits tool events at `turn_start` (set in `handle_message`) into `this_turn_actions` and `earlier_tool_results`, and reports `results_match_current_parameters`; `project_manager.py` handles project selection/creation (questionary CLI).
- `agent_tool.py` — `AgentToolMechReduction.run_drgep`: builds a constant-volume autoignition condition grid (T step 200 K, P step 10, φ step 0.5, two-fuel blends swept in 25% steps; oxidizer air) and runs DRGEP at max IDT errors 5/10/20%. Mechanism name `X` maps to `data/detailed_mechanisms/X.yaml`. Outputs: `outputs/reduced_mechanisms/{meta,metrics}/<date>-<ID>-<mech>-error<N>-*.pkl`. It **wipes `temp/`** on construction.

## pymars (`src/pymars/`)

Vendored and modified copy of pyMARS (DRG, DRGEP, PFA, sampling, sensitivity analysis). The agent calls `pymars.pymars.parse_inputs` and `pymars.drgep.run_drgep_multi` directly (one sampling + one memoized set of reduced-candidate simulations shared by all error limits; `run_drgep` is the single-limit wrapper); `drgep.retrieve_next_ID` provides run IDs. `pymars_v0.py` and `test.py` are old/experimental.

## Fine-tuning (`fine-tuning/`)

QLoRA SFT of Qwen3-8B to map a case description to `{"input_parameters": {...}}` (see `fine-tuning/README.md` for details). Designed for Linux/WSL with 3 GPUs. From `fine-tuning/`:

- Train (validates data, then `accelerate launch` on 3 GPUs): `bash scripts/run_train.sh [config]` (default `configs/qlora.yaml`, Qwen3-8B; `configs/qlora-qwen3.5-2b.yaml` for the multimodal Qwen3.5-2B, trained and used text-only). `scripts/run_eval.sh [config]` likewise.
- Text-only and multimodal base models are both supported (`model.multimodal: auto|true|false`). `lora.target_modules: language-linear` puts LoRA on the language model's linear layers only (identical to `all-linear` for text-only models; excludes the vision encoder/projector). For multimodal models `validate_dataset.py` also checks that every prompt renders identically through the tokenizer (training) and the processor (agent). Qwen3.5's processor needs `torchvision` (video preprocessor), in both the fine-tuning and agent environments; `flash-linear-attention`/`causal-conv1d` speed up its linear-attention layers.
- Validate dataset only: `python src/validate_dataset.py --config configs/qlora.yaml`
- Evaluate adapter / base: `python src/evaluate_model.py --config configs/qlora.yaml --split test [--base-only]`
- Single inference: `python src/inference.py "description..."`; select a run with `--run-name`.

Each run goes to `outputs/qwen3-8b-qlora/runs/<run-name>/`; `latest_run.json` points to the newest completed run (which the agent picks up automatically). Thinking is disabled in training, evaluation and inference prompts.

## Untracked/ignored directories

`models/` (local HF snapshots, e.g. `models/Qwen3-8B`), `outputs/`, `projects/`, `temp/`, `old/`, `bash/` (cluster rsync script) are gitignored.
