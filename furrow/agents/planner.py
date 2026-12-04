from __future__ import annotations

from pathlib import Path

from furrow.agents.parsing import parse_plan
from furrow.agents.prompts import PLANNER_PROMPT, PLANNER_SYSTEM
from furrow.config import Plan, Settings
from furrow.config import settings as global_settings
from furrow.llm import LLMClient


class PlannerAgent:
    def __init__(
        self,
        client: LLMClient | None = None,
        settings: Settings | None = None,
        workspace: Path | None = None,
    ) -> None:
        self.settings = settings if settings is not None else global_settings
        self.client = client if client is not None else LLMClient(settings=self.settings)
        self.workspace = Path(workspace) if workspace is not None else Path(self.settings.workspace)

    async def plan(self, goal: str, context: str = "") -> Plan:
        project_context = self._get_project_context()
        prompt = PLANNER_PROMPT + "\n\nGoal: " + goal
        if project_context:
            prompt += "\n\nProject Context:\n" + project_context
        if context:
            prompt += "\n\nContext:\n" + context

        model = self.settings.planner_model
        response = await self.client.complete(prompt, system=PLANNER_SYSTEM, model=model)
        try:
            return parse_plan(response)
        except ValueError as first:
            stricter = (
                prompt
                + "\n\nYour previous reply could not be parsed. Reply with ONLY a JSON object "
                + "matching the required shape, no prose, no markdown fences."
            )
            response2 = await self.client.complete(stricter, system=PLANNER_SYSTEM, model=model)
            try:
                return parse_plan(response2)
            except ValueError as second:
                raw = response2 if isinstance(response2, str) else str(response2)
                raise ValueError(
                    "Planner output could not be parsed. "
                    f"attempt 1: {first}. attempt 2: {second}. Response: {raw[:500]}"
                ) from second

    def _get_project_context(self) -> str:
        """Gather relevant project context for the planner."""
        parts = []

        # Check for key configuration files
        config_files = [
            "pyproject.toml",
            "package.json",
            "Cargo.toml",
            "go.mod",
            "pom.xml",
            "build.gradle",
            "Makefile",
            "docker-compose.yml",
            "Dockerfile",
            "README.md",
            ".github/workflows",
        ]

        for config in config_files:
            path = self.workspace / config
            if path.exists():
                if path.is_file():
                    try:
                        content = path.read_text(encoding="utf-8", errors="replace")
                        # Truncate to keep context manageable
                        if len(content) > 2000:
                            content = content[:2000] + "\n[... truncated ...]"
                        parts.append(f"=== {config} ===\n{content}")
                    except Exception:
                        parts.append(f"=== {config} === (could not read)")
                elif path.is_dir():
                    try:
                        files = list(path.glob("**/*"))[:20]
                        parts.append(f"=== {config}/ ===\n" + "\n".join(str(f.relative_to(self.workspace)) for f in files))
                    except Exception:
                        parts.append(f"=== {config}/ === (could not list)")

        # List top-level directories to understand project structure
        try:
            top_dirs = [d.name for d in self.workspace.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if top_dirs:
                parts.append(f"=== Project Structure ===\nTop-level directories: {', '.join(sorted(top_dirs))}")
        except Exception:
            pass

        return "\n\n".join(parts) if parts else ""
