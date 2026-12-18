"""Browser interface (Gradio) for CombustionAgent.

Private by design:
- binds to 127.0.0.1 only (reach it through an SSH tunnel, never directly over the network);
- never creates a public gradio.live share link;
- Gradio analytics are disabled and the theme uses local fonts (no Google Fonts requests);
- the repository folder is blocked from being served as files, and the API page is hidden;
- optional login: set COMBUSTION_WEB_PASSWORD (and optionally COMBUSTION_WEB_USER) in the
  environment. Do not pass passwords on the command line: other cluster users can see it.

Usage, on the GPU node, from the repository root:
    python scripts/web.py [--port 7860] [--orchestrator-model ID] [--debug]
Then, on your own computer:
    ssh -L 7860:localhost:7860 -J <user>@<login-node> <user>@<gpu-node>
and open http://localhost:7860
"""
import os

# Must be set before gradio is imported.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import argparse
import inspect
import queue
import threading
from pathlib import Path

import gradio as gr

from CombustionAgent.agent import Agent
from CombustionAgent.console import logger, setup_logging
from CombustionAgent.output import Output, set_sink, terminal_sink
from CombustionAgent.state_summary import side_panel_markdown

_DONE = object()


def _supported(func, kwargs: dict) -> dict:
    """Keep only the keyword arguments this Gradio version accepts (APIs differ between 4, 5 and 6)."""
    parameters = inspect.signature(func).parameters
    return {key: value for key, value in kwargs.items() if key in parameters}


def to_chat_message(output: Output) -> dict:
    """Map an agent output to a Gradio chat message (messages format)."""
    if output.kind == "message":
        return {"role": "assistant", "content": output.body}
    if output.kind == "status":
        return {"role": "assistant", "content": f"*{output.body.strip()}*"}
    body = output.body if output.kind == "panel" else f"```text\n{output.body}\n```"
    # A title in metadata renders as a collapsible block, which keeps long lists out of the way.
    return {"role": "assistant", "content": body, "metadata": {"title": output.title or output.kind}}


class WebApp:
    def __init__(self, agent: Agent):
        self.agent = agent
        self.projects = agent.project_manager
        # One GPU and one agent: run one action at a time, whatever the number of browser tabs.
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ helpers

    def project_choices(self) -> list[tuple[str, str]]:
        projects = sorted(self.projects.get_projects(), key=lambda p: p["id"], reverse=True)
        return [(f"{p.get('name') or 'Untitled'} ({p['id']})", p["id"]) for p in projects]

    def stream(self, action, *args):
        """Run an agent action in a worker thread and yield its outputs as they are emitted."""
        outputs: queue.Queue = queue.Queue()

        def sink(output: Output) -> None:
            terminal_sink(output)  # keep the server terminal as a log of the session
            outputs.put(output)

        def worker() -> None:
            with self.lock:
                previous = set_sink(sink)
                try:
                    action(*args)
                except Exception as exc:  # show the error in the page; the traceback goes to the terminal
                    logger.exception("Web action failed")
                    outputs.put(Output("message", f"**Error:** {type(exc).__name__}: {exc}", title="Error"))
                finally:
                    set_sink(previous)
                    outputs.put(_DONE)

        threading.Thread(target=worker, daemon=True).start()
        while (item := outputs.get()) is not _DONE:
            yield item

    def panel(self, project_id: str | None) -> str:
        """Side panel: the current parameters of this project (read-only; changes go through the chat)."""
        state = self.agent.state
        if not project_id or state is None or state.project_id != project_id:
            return side_panel_markdown(None)
        return side_panel_markdown(state)

    # ------------------------------------------------------------------ event handlers

    def open_project(self, project_id: str | None):
        if not project_id:
            yield [], None, self.panel(None)
            return
        history: list[dict] = []
        for output in self.stream(self.agent.open_project, project_id, False):
            history.append(to_chat_message(output))
            yield history, project_id, self.panel(project_id)
        yield history, project_id, self.panel(project_id)

    def create_project(self, name: str):
        project_id = self.projects.create_new_project((name or "").strip() or "Untitled")
        history: list[dict] = []
        dropdown = gr.update(choices=self.project_choices(), value=project_id)
        yield history, project_id, dropdown, "", self.panel(None)
        for output in self.stream(self.agent.open_project, project_id, True):
            history.append(to_chat_message(output))
            yield history, project_id, gr.update(), "", self.panel(project_id)
        yield history, project_id, gr.update(), "", self.panel(project_id)

    def _turn(self, project_id: str, text: str) -> None:
        state = self.agent.state
        if state is None or state.project_id != project_id:
            # Another tab used another project in the meantime: switch back silently.
            self.agent.open_project(project_id, announce=False)
        self.agent.handle_message(text)

    def send(self, text: str, history: list[dict], project_id: str | None):
        text = (text or "").strip()
        history = list(history or [])
        if not text:
            yield history, "", self.panel(project_id)
            return
        if not project_id:
            history.append({"role": "assistant", "content": "Select or create a project first."})
            yield history, text, self.panel(None)
            return
        history.append({"role": "user", "content": text})
        yield history, "", self.panel(project_id)
        # The panel is refreshed with every output, so tool results show up as they happen.
        for output in self.stream(self._turn, project_id, text):
            history.append(to_chat_message(output))
            yield history, "", self.panel(project_id)
        yield history, "", self.panel(project_id)

    # ------------------------------------------------------------------ layout

    def build(self, theme) -> gr.Blocks:
        # fill_width: use the whole browser width instead of Gradio's centred fixed-width column.
        blocks_kwargs = {"title": "CombustionAgent", "theme": theme, "fill_width": True}
        with gr.Blocks(**_supported(gr.Blocks.__init__, blocks_kwargs)) as demo:
            current_project = gr.State(None)
            gr.Markdown("## CombustionAgent")
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    project = gr.Dropdown(label="Project", choices=self.project_choices(), value=None)
                    refresh = gr.Button("Refresh list", size="sm")
                    new_name = gr.Textbox(label="New project name", placeholder="e.g. NH3 gas turbine")
                    create = gr.Button("Create project", variant="secondary")
                with gr.Column(scale=4):
                    # Height follows the browser window (minus the title and the input row).
                    chat_kwargs = {"label": "Conversation", "height": "calc(100vh - 230px)",
                                   "min_height": 400, "type": "messages"}
                    chatbot = gr.Chatbot(**_supported(gr.Chatbot.__init__, chat_kwargs))
                    with gr.Row():
                        message = gr.Textbox(placeholder="Describe your case, answer a question, or ask about "
                                                         "a mechanism...", show_label=False, scale=8)
                        send = gr.Button("Send", variant="primary", scale=1)
                with gr.Column(scale=2, min_width=300):
                    parameters = gr.Markdown(side_panel_markdown(None))

            # .input fires only on user selection, not when create_project sets the value.
            project.input(self.open_project, inputs=project, outputs=[chatbot, current_project, parameters])
            refresh.click(lambda: gr.update(choices=self.project_choices()), outputs=project)
            create.click(self.create_project, inputs=new_name,
                         outputs=[chatbot, current_project, project, new_name, parameters])
            for trigger in (message.submit, send.click):
                trigger(self.send, inputs=[message, chatbot, current_project], outputs=[chatbot, message, parameters])
        return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="CombustionAgent web interface (private, localhost only)")
    parser.add_argument("--orchestrator-model", default=None)
    parser.add_argument("--database", default="data/database/2026-09-14-database-mechanisms-H2-NH3-preliminary.json")
    parser.add_argument("--projects", default="projects/")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Interface to bind. Keep 127.0.0.1 and use an SSH tunnel.")
    parser.add_argument("--debug", action="store_true", help="Show extractor/editor debug output (COMBUSTION_DEBUG=1)")
    args = parser.parse_args()
    if args.debug:
        os.environ["COMBUSTION_DEBUG"] = "1"
    if args.host not in {"127.0.0.1", "localhost"}:
        logger.warning("Binding to %s: the interface is reachable by others on that network.", args.host)

    setup_logging()
    agent = Agent(model_name=args.orchestrator_model, database_path=args.database, project_path=args.projects)
    agent.project_manager.clean_projects()
    app = WebApp(agent)

    # Local system fonts: the default theme would download fonts from Google.
    theme = gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"])
    demo = app.build(theme)
    demo.queue(**_supported(demo.queue, {"default_concurrency_limit": 1}))

    password = os.environ.get("COMBUSTION_WEB_PASSWORD")
    auth = (os.environ.get("COMBUSTION_WEB_USER", "user"), password) if password else None
    launch_kwargs = {
        "server_name": args.host, "server_port": args.port,
        "share": False,                               # never create a public gradio.live link
        "auth": auth,
        "show_api": False, "footer_links": [],         # hide the API page (Gradio 4/5 and 6)
        "blocked_paths": [str(Path.cwd().resolve())],  # never serve repository files
        "show_error": True, "inbrowser": False,
        "theme": theme,                                # Gradio 6 takes the theme here
    }
    try:
        demo.launch(**_supported(demo.launch, launch_kwargs))
    finally:
        agent.close_session()
        agent.model_manager.unload_model()


if __name__ == "__main__":
    main()
