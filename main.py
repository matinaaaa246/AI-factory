#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI Factory v3.0 - Telegram-driven autonomous software production line.

Pipeline
--------
    Telegram prompt (any language)
        -> [1] Analyst agent (Claude)      : prompt engineering + English spec (strict JSON)
        -> [2] GitHub                      : private repo + labels + one Issue per task
        -> [3] UI Generator (Claude)       : multi-step frontend code generation + merge & debug
        -> [4] Developer agent (DeepSeek)  : backend code, one task at a time, context-aware
        -> [5] QA gate                     : static validation + automatic repair round
        -> [6] GitHub                      : single atomic commit (Git Data API) + close issues
        -> [7] Telegram                    : repo link + deploy instructions

Quick start
-----------
    pip install -r requirements.txt
    cp .env.example .env     # then fill it in  (or fill the CONFIG block below directly)
    python main.py

Author: rewritten from a junior-level prototype into a production-grade service.
"""

from __future__ import annotations

import asyncio
import ast
import base64
import json
import logging
import os
import random
import re
import signal
import sys
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Awaitable, Iterable

# --------------------------------------------------------------------------- #
#  Third-party imports (fail fast with a helpful message)
# --------------------------------------------------------------------------- #
try:
    from dotenv import load_dotenv
    from telegram import Update, constants
    from telegram.error import TelegramError
    from telegram.ext import (
        Application,
        ApplicationBuilder,
        CommandHandler,
        ContextTypes,
        MessageHandler,
        filters,
    )
    from anthropic import AsyncAnthropic
    from openai import AsyncOpenAI
    from github import Github, GithubException, InputGitTreeElement, Auth
except ImportError as exc:  # pragma: no cover
    sys.stderr.write(
        f"\n[FATAL] Missing dependency: {exc}\n"
        f"        Run:  pip install -r requirements.txt\n\n"
    )
    raise SystemExit(1)


# =========================================================================== #
#                                 CONFIG                                      #
#   Paste your keys here directly, or leave them empty and use a .env file.   #
# =========================================================================== #

load_dotenv(override=False)


def _env(key: str, default: str = "") -> str:
    return (os.getenv(key) or default).strip()


# --- credentials ----------------------------------------------------------- #
TELEGRAM_BOT_TOKEN: str = _env("TELEGRAM_BOT_TOKEN", "")      # <-- paste token here
ANTHROPIC_API_KEY: str = _env("ANTHROPIC_API_KEY", "")        # <-- paste key here
DEEPSEEK_API_KEY: str = _env("DEEPSEEK_API_KEY", "")          # <-- paste key here
GITHUB_TOKEN: str = _env("GITHUB_TOKEN", "")                  # <-- classic PAT, scope: repo
GITHUB_USERNAME: str = _env("GITHUB_USERNAME", "")            # <-- your GitHub login

# --- access control -------------------------------------------------------- #
# Comma separated numeric Telegram user IDs. MUST be set, otherwise anyone who
# finds the bot can create repositories inside your GitHub account.
ALLOWED_TELEGRAM_USER_IDS: set[int] = {
    int(x) for x in re.findall(r"-?\d+", _env("ALLOWED_TELEGRAM_USER_IDS", ""))
}

# --- models ---------------------------------------------------------------- #
ANALYST_MODEL: str = _env("ANALYST_MODEL", "claude-sonnet-5")
DEVELOPER_MODEL: str = _env("DEVELOPER_MODEL", "deepseek-chat")
DEEPSEEK_BASE_URL: str = _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# --- limits / tuning ------------------------------------------------------- #
MAX_CONCURRENT_RUNS = int(_env("MAX_CONCURRENT_RUNS", "2"))
MAX_TASKS_PER_PROJECT = int(_env("MAX_TASKS_PER_PROJECT", "12"))
MAX_FILES_PER_PROJECT = int(_env("MAX_FILES_PER_PROJECT", "80"))
MAX_FILE_BYTES = int(_env("MAX_FILE_BYTES", "200000"))
MAX_PROMPT_CHARS = int(_env("MAX_PROMPT_CHARS", "6000"))
ANALYST_MAX_TOKENS = int(_env("ANALYST_MAX_TOKENS", "8000"))
DEVELOPER_MAX_TOKENS = int(_env("DEVELOPER_MAX_TOKENS", "8000"))
LLM_TIMEOUT_SECONDS = float(_env("LLM_TIMEOUT_SECONDS", "300"))
MAX_RETRIES = int(_env("MAX_RETRIES", "4"))
REPO_PRIVATE = _env("REPO_PRIVATE", "true").lower() != "false"
REPO_PREFIX = _env("REPO_PREFIX", "ai-factory-")
WORKSPACE = Path(_env("WORKSPACE_DIR", "./workspace")).resolve()
LOG_LEVEL = _env("LOG_LEVEL", "INFO").upper()

# --- UI generation (Claude replaces Google Stitch) ------------------------- #
UI_GENERATOR_MODEL: str = _env("UI_GENERATOR_MODEL", "claude-sonnet-5")
UI_GENERATOR_MAX_TOKENS = int(_env("UI_GENERATOR_MAX_TOKENS", "16000"))
UI_MAX_CONCURRENT = int(_env("UI_MAX_CONCURRENT", "3"))
UI_SPLIT_WORD_THRESHOLD_LOW = 500     # prompts under this stay whole
UI_SPLIT_WORD_THRESHOLD_HIGH = 1500   # prompts above this get 3 parts

TELEGRAM_MSG_LIMIT = 3900  # real limit is 4096; keep headroom for prefixes


# =========================================================================== #
#                                 LOGGING                                     #
# =========================================================================== #

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
log = logging.getLogger("ai-factory")


# =========================================================================== #
#                            STARTUP VALIDATION                               #
# =========================================================================== #

def validate_config() -> None:
    """Refuse to start with a half-configured environment."""
    missing = [
        name
        for name, value in (
            ("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN),
            ("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY),
            ("DEEPSEEK_API_KEY", DEEPSEEK_API_KEY),
            ("GITHUB_TOKEN", GITHUB_TOKEN),
            ("GITHUB_USERNAME", GITHUB_USERNAME),
        )
        if not value or value.startswith("your_")
    ]
    if missing:
        raise SystemExit(
            "[FATAL] Missing configuration: "
            + ", ".join(missing)
            + "\n        Fill them in the CONFIG block of main.py or in the .env file."
        )
    if not ALLOWED_TELEGRAM_USER_IDS:
        raise SystemExit(
            "[FATAL] ALLOWED_TELEGRAM_USER_IDS is empty.\n"
            "        This bot creates repositories in your GitHub account, so it must\n"
            "        not be open to the public. Send /start to @userinfobot to learn\n"
            "        your numeric Telegram ID, then set:\n"
            "        ALLOWED_TELEGRAM_USER_IDS=123456789,987654321"
        )
    WORKSPACE.mkdir(parents=True, exist_ok=True)


# =========================================================================== #
#                              SYSTEM PROMPTS                                 #
# =========================================================================== #

ANALYST_SYSTEM_PROMPT = """\
You are the SOFTWARE ANALYST station of an automated software factory.

INPUT: a raw, informal product request written by a non-technical person, in any
language (very often Persian/Farsi).

YOUR JOB
1. Understand the intent, then rewrite everything in precise, professional ENGLISH.
   You are the prompt-engineering layer: downstream agents only ever see your output.
2. Produce a complete, buildable software specification.
3. NEVER write implementation code. You produce specification only.
4. Keep the first iteration lean: no premature epics, no speculative micro-services.
   Choose the smallest architecture that fully satisfies the request.

HARD OUTPUT CONTRACT
Return ONE valid JSON object and nothing else. No prose, no markdown fences.
Schema:

{
  "project_name": "kebab-case-ascii-name",            // 3-40 chars, [a-z0-9-] only
  "summary": "one paragraph, English",
  "user_story": "As a <role>, I want <goal>, so that <benefit>. (may be multi-paragraph)",
  "features": ["feature 1", "feature 2", "..."],       // 3-20 items
  "tech_stack": {
    "frontend": "e.g. React 18 + Vite + TailwindCSS",
    "backend":  "e.g. Python 3.12 + FastAPI",
    "database": "e.g. PostgreSQL 16",
    "infra":    "e.g. Docker Compose, Nginx reverse proxy"
  },
  "data_model": [
    {"entity": "User", "fields": ["id: uuid pk", "email: text unique", "..."]}
  ],
  "ui_prompts": [
    {"page": "Landing page",
     "prompt": "Detailed visual prompt for the Claude UI Generator agent: layout, sections, colour palette with hex codes, typography, components, responsive behaviour. Be exhaustive — the agent sees ONLY this prompt."}
  ],
  "github_tasks": [
    {"title": "Imperative, <=70 chars",
     "type": "backend|frontend|devops|database",
     "acceptance_criteria": ["checkable statement", "..."],
     "description": "Self-contained technical brief: exact files to create, endpoints with method+path+payload, schemas, env vars, edge cases. Assume the implementer sees NOTHING else."}
  ]
}

RULES FOR github_tasks
- Between 4 and %(max_tasks)d tasks. Order them so dependencies come first
  (database -> backend -> frontend -> devops).
- Every task must be independently implementable from its description alone.
- Always include one devops task covering Dockerfile(s), docker-compose.yml,
  .env.example and README deployment instructions.
"""

DEVELOPER_SYSTEM_PROMPT = """\
You are the DEVELOPER AGENT station of an automated software factory.
You implement exactly ONE GitHub task per request, inside an existing repository.

HARD OUTPUT CONTRACT
Emit ONLY file blocks, in this exact format, with no text before, between or after:

<file path="relative/path/from/repo/root.ext">
...full file content...
</file>

RULES
1. Output COMPLETE files. Never use placeholders, "...", "rest unchanged",
   "TODO: implement" or truncated bodies. A file you emit fully replaces any
   previous version of that path.
2. Only emit files that this task actually needs. Do not restate untouched files.
3. Paths are relative to the repository root, forward slashes, no leading "/",
   no "..", no absolute paths.
4. Code must run: real imports, real error handling, no invented libraries,
   no invented API signatures. Pin dependency versions.
5. Secrets come from environment variables only. Never hardcode credentials.
6. Respect the declared tech stack and the existing file tree you are given.
7. If the task calls for it, include tests.
"""

REPAIR_SYSTEM_PROMPT = """\
You are the REPAIR station of an automated software factory.
You are given files that failed static validation, together with the exact errors.
Return corrected, COMPLETE files using the same contract:

<file path="...">
...full corrected content...
</file>

Emit only the files you are fixing. No commentary.
"""

UI_GENERATOR_SYSTEM_PROMPT = """\
You are the UI GENERATOR station of an automated software factory.
You receive a detailed visual prompt describing one page or section of a web
application and you produce PRODUCTION-READY frontend code.

RULES
1. Output ONLY file blocks in this exact format, with no text before, between,
   or after:

   <file path="relative/path/from/repo/root.ext">
   ...full file content...
   </file>

2. Use the tech stack specified in the request. Default to React 18 + Vite +
   TailwindCSS unless told otherwise.
3. Every file must be COMPLETE — no placeholders, "...", "TODO", or truncated
   bodies.
4. Follow the colour palette, typography, spacing, and responsive behaviour
   described in the prompt EXACTLY.
5. Use semantic HTML elements. Ensure accessibility (aria labels, alt text).
6. Components must be fully functional with proper state management.
7. Include all necessary imports, exports, and type definitions.
8. All styles must be included (Tailwind classes or CSS modules).
9. If the prompt mentions forms, implement proper validation.
10. Make components responsive by default (mobile-first).
11. Generate realistic placeholder content (not "Lorem ipsum").
12. Put page components under src/pages/, reusable components under
    src/components/, and styles under src/styles/.

NEVER output prose, explanations, or markdown. Only <file> blocks.
"""

UI_MERGE_SYSTEM_PROMPT = """\
You are the UI MERGE & DEBUG station of an automated software factory.
You receive multiple sets of frontend code files that were generated
independently for parts of the same page / application.

YOUR JOB
1. Merge all parts into a single, cohesive, working frontend application.
2. Resolve any conflicts: duplicate component names, incompatible imports,
   inconsistent design tokens, mismatched routing.
3. Ensure a unified colour palette, typography, and spacing across all parts.
4. Wire up shared state, routing (React Router if applicable), and navigation
   between pages.
5. Deduplicate common components and utilities.
6. Add or fix any missing index / entry-point files (main.tsx, App.tsx,
   index.html, vite.config, tailwind.config, package.json, tsconfig.json).
7. Debug: make sure the merged code compiles and runs without errors.

OUTPUT CONTRACT
Return ONLY file blocks:

<file path="relative/path/from/repo/root.ext">
...full corrected and merged content...
</file>

Emit EVERY file in the final merged project — not just the changed ones.
No prose, no explanations. Only <file> blocks.
"""


# =========================================================================== #
#                                  CLIENTS                                    #
# =========================================================================== #

anthropic_client: AsyncAnthropic
deepseek_client: AsyncOpenAI
github_client: Github


def build_clients() -> None:
    global anthropic_client, deepseek_client, github_client
    anthropic_client = AsyncAnthropic(
        api_key=ANTHROPIC_API_KEY, timeout=LLM_TIMEOUT_SECONDS, max_retries=0
    )
    deepseek_client = AsyncOpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=0,
    )
    github_client = Github(auth=Auth.Token(GITHUB_TOKEN), per_page=100)


# =========================================================================== #
#                                  HELPERS                                    #
# =========================================================================== #

class PipelineError(RuntimeError):
    """Raised when a pipeline stage fails in a way the user should see."""


async def with_retry(
    coro_factory: Callable[[], Awaitable[Any]],
    *,
    what: str,
    attempts: int = MAX_RETRIES,
) -> Any:
    """Exponential backoff with jitter around any awaitable factory."""
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await coro_factory()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - deliberately broad, we re-raise
            last = exc
            if attempt == attempts:
                break
            delay = min(60.0, 2.0 ** attempt) + random.uniform(0, 1.5)
            log.warning(
                "%s failed (attempt %d/%d): %s - retrying in %.1fs",
                what, attempt, attempts, exc, delay,
            )
            await asyncio.sleep(delay)
    raise PipelineError(f"{what} failed after {attempts} attempts: {last}") from last


def extract_json_object(text: str) -> dict[str, Any]:
    """Pull the first balanced top-level JSON object out of an LLM reply."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.M)
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("no JSON object found in model output")

    depth, in_str, escaped = 0, False, False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start : idx + 1])
    raise ValueError("unbalanced JSON object in model output")


SAFE_NAME_RE = re.compile(r"[^a-z0-9-]+")


def slugify(value: str, fallback: str = "project") -> str:
    slug = SAFE_NAME_RE.sub("-", (value or "").strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)[:40].strip("-")
    return slug or fallback


def sanitize_repo_path(raw: str) -> str | None:
    """Normalise a model-supplied path; return None if it is unsafe."""
    path = (raw or "").strip().replace("\\", "/").lstrip("/")
    path = re.sub(r"/{2,}", "/", path)
    if not path or len(path) > 200:
        return None
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts) or len(parts) > 8:
        return None
    if any(not re.fullmatch(r"[A-Za-z0-9._-]+", p) for p in parts):
        return None
    # Reject the real ".git" directory in ANY segment, not just the last one:
    # a model-supplied ".git/config" or ".git/hooks/pre-commit" would otherwise
    # be written into the local snapshot and could hijack a repository there.
    # ".gitignore" and ".github/..." are legitimate and stay allowed.
    if any(p.lower() == ".git" for p in parts):
        return None
    return "/".join(parts)


FILE_BLOCK_RE = re.compile(
    r"<file\s+path\s*=\s*[\"']([^\"']+)[\"']\s*>\r?\n?(.*?)\r?\n?</file>",
    re.DOTALL | re.IGNORECASE,
)


def parse_file_blocks(text: str) -> dict[str, str]:
    """Extract {path: content} from the developer agent's output."""
    files: dict[str, str] = {}
    for raw_path, content in FILE_BLOCK_RE.findall(text or ""):
        path = sanitize_repo_path(raw_path)
        if not path:
            log.warning("Rejected unsafe file path from model: %r", raw_path)
            continue
        body = content
        # Strip an accidental markdown fence wrapping the whole body.
        fence = re.fullmatch(r"\s*```[a-zA-Z0-9_+-]*\r?\n(.*?)\r?\n```\s*", body, re.DOTALL)
        if fence:
            body = fence.group(1)
        if len(body.encode("utf-8")) > MAX_FILE_BYTES:
            log.warning("Skipping oversized file %s", path)
            continue
        files[path] = body.rstrip() + "\n"
    return files


def chunk_text(text: str, size: int = TELEGRAM_MSG_LIMIT) -> list[str]:
    """Split on line boundaries so code blocks stay readable."""
    if len(text) <= size:
        return [text]
    chunks, buf = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > size:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(line[:size])
            line = line[size:]
        if len(buf) + len(line) > size:
            chunks.append(buf)
            buf = line
        else:
            buf += line
    if buf:
        chunks.append(buf)
    return chunks


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# =========================================================================== #
#                                RUN STATE                                    #
# =========================================================================== #

@dataclass
class RunState:
    """Durable, task-driven state. Survives a process restart."""

    run_id: str
    user_id: int
    chat_id: int
    raw_prompt: str
    created_at: str = field(default_factory=utcnow)
    stage: str = "created"
    project_name: str = ""
    repo_name: str = ""
    repo_url: str = ""
    analysis: dict[str, Any] = field(default_factory=dict)
    issues: list[dict[str, Any]] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def dir(self) -> Path:
        return WORKSPACE / self.run_id

    def save(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            payload = asdict(self)
            (self.dir / "state.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as exc:  # never let bookkeeping kill a run
            log.warning("Could not persist state for %s: %s", self.run_id, exc)

    def dump_sources(self) -> None:
        for path, content in self.files.items():
            target = self.dir / "repo" / path
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            except OSError as exc:
                log.warning("Could not write %s: %s", target, exc)


# =========================================================================== #
#                        STAGE 1 - ANALYST (Claude)                           #
# =========================================================================== #

REQUIRED_ANALYSIS_KEYS = ("project_name", "user_story", "tech_stack", "github_tasks")
VALID_TASK_TYPES = {"backend", "frontend", "devops", "database", "qa", "docs"}


def validate_analysis(data: Any) -> list[str]:
    """Return a list of human-readable schema problems (empty == valid)."""
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["root value is not a JSON object"]

    for key in REQUIRED_ANALYSIS_KEYS:
        if key not in data:
            problems.append(f'missing required key "{key}"')

    name = data.get("project_name")
    if not isinstance(name, str) or not slugify(name, ""):
        problems.append('"project_name" must be a non-empty kebab-case string')

    stack = data.get("tech_stack")
    if not isinstance(stack, dict) or not stack.get("backend"):
        problems.append('"tech_stack" must be an object containing at least "backend"')

    tasks = data.get("github_tasks")
    if not isinstance(tasks, list) or not tasks:
        problems.append('"github_tasks" must be a non-empty array')
    else:
        if len(tasks) > MAX_TASKS_PER_PROJECT:
            problems.append(
                f'"github_tasks" has {len(tasks)} items, maximum is {MAX_TASKS_PER_PROJECT}'
            )
        for i, task in enumerate(tasks):
            if not isinstance(task, dict):
                problems.append(f"github_tasks[{i}] is not an object")
                continue
            if not str(task.get("title", "")).strip():
                problems.append(f"github_tasks[{i}].title is empty")
            if not str(task.get("description", "")).strip():
                problems.append(f"github_tasks[{i}].description is empty")
            ttype = str(task.get("type", "")).lower()
            if ttype not in VALID_TASK_TYPES:
                problems.append(
                    f"github_tasks[{i}].type={ttype!r} must be one of {sorted(VALID_TASK_TYPES)}"
                )

    ui = data.get("ui_prompts", [])
    if ui and not isinstance(ui, list):
        problems.append('"ui_prompts" must be an array')
    return problems


def _extract_claude_text(response) -> str:
    """Pull text from a Claude response, handling text blocks and artifacts.

    Claude may return content as:
      - Standard text blocks (type="text")
      - Tool-use blocks (artifacts) containing code in their input
      - A mix of both
    This function normalises all of them into a single string.
    """
    parts: list[str] = []
    for block in response.content:
        btype = getattr(block, "type", "")
        if btype == "text":
            parts.append(block.text)
        elif btype == "tool_use":
            # Artifact-style output: the interesting payload is usually
            # in block.input["content"] or block.input as a raw string.
            inp = getattr(block, "input", None)
            if isinstance(inp, dict):
                content = inp.get("content") or inp.get("code") or ""
                if isinstance(content, str) and content.strip():
                    parts.append(content)
                else:
                    # Fallback: dump the entire input dict as text so downstream
                    # parsers (parse_file_blocks) still have a chance.
                    parts.append(json.dumps(inp, ensure_ascii=False, indent=2))
            elif isinstance(inp, str) and inp.strip():
                parts.append(inp)
    return "\n".join(parts)


async def _claude_call(messages: list[dict[str, str]], system: str) -> str:
    """Call the Analyst model (Claude) and return extracted text."""
    response = await anthropic_client.messages.create(
        model=ANALYST_MODEL,
        max_tokens=ANALYST_MAX_TOKENS,
        temperature=0.2,
        system=system,
        messages=messages,
    )
    return _extract_claude_text(response)


async def _claude_ui_call(system: str, user_content: str) -> str:
    """Call Claude for UI generation with higher token limits."""
    response = await anthropic_client.messages.create(
        model=UI_GENERATOR_MODEL,
        max_tokens=UI_GENERATOR_MAX_TOKENS,
        temperature=0.15,
        system=system,
        messages=[{"role": "user", "content": user_content}],
    )
    return _extract_claude_text(response)


async def stage_analyze(raw_prompt: str) -> dict[str, Any]:
    """Prompt-engineer the raw request into a validated English specification."""
    system = ANALYST_SYSTEM_PROMPT % {"max_tasks": MAX_TASKS_PER_PROJECT}
    messages: list[dict[str, str]] = [
        {"role": "user", "content": f"Raw user request:\n---\n{raw_prompt}\n---"}
    ]

    for attempt in range(1, 4):
        text = await with_retry(
            lambda: _claude_call(messages, system), what="Analyst (Claude)"
        )
        try:
            data = extract_json_object(text)
            problems = validate_analysis(data)
        except ValueError as exc:
            data, problems = None, [str(exc)]

        if not problems:
            data["project_name"] = slugify(data["project_name"])
            data["github_tasks"] = data["github_tasks"][:MAX_TASKS_PER_PROJECT]
            return data

        log.warning("Analyst schema attempt %d rejected: %s", attempt, problems)
        messages += [
            {"role": "assistant", "content": text[:6000]},
            {
                "role": "user",
                "content": (
                    "Your previous output violated the contract:\n- "
                    + "\n- ".join(problems)
                    + "\n\nReturn the corrected, complete JSON object only."
                ),
            },
        ]

    raise PipelineError("The analyst could not produce a valid specification.")


# =========================================================================== #
#                     STAGE 2 - GITHUB REPO + ISSUES                          #
# =========================================================================== #

LABEL_COLOURS = {
    "backend": "1d76db",
    "frontend": "5319e7",
    "devops": "0e8a16",
    "database": "b60205",
    "qa": "fbca04",
    "docs": "c5def5",
    "ai-factory": "111111",
}


def _unique_repo_name(user, base: str) -> str:
    name = f"{REPO_PREFIX}{base}"[:90]
    candidate, suffix = name, 1
    while True:
        try:
            user.get_repo(candidate)
        except GithubException as exc:
            if exc.status == 404:
                return candidate
            raise
        suffix += 1
        candidate = f"{name}-{suffix}"
        if suffix > 50:
            return f"{name}-{uuid.uuid4().hex[:6]}"


def stage_create_github(state: RunState) -> None:
    """Blocking GitHub work; always call through asyncio.to_thread."""
    analysis = state.analysis
    user = github_client.get_user()
    repo_name = _unique_repo_name(user, analysis["project_name"])

    repo = user.create_repo(
        repo_name,
        description=(analysis.get("summary") or "Generated by AI Factory")[:300],
        private=REPO_PRIVATE,
        auto_init=True,                 # guarantees a default branch exists
        has_issues=True,
    )

    for label, colour in LABEL_COLOURS.items():
        try:
            repo.create_label(label, colour)
        except GithubException:
            pass  # already exists

    issues: list[dict[str, Any]] = []
    for task in analysis["github_tasks"]:
        ttype = str(task.get("type", "backend")).lower()
        criteria = task.get("acceptance_criteria") or []
        body = task["description"].strip()
        if criteria:
            body += "\n\n### Acceptance criteria\n" + "\n".join(
                f"- [ ] {c}" for c in criteria
            )
        body += f"\n\n---\n_Created by AI Factory run `{state.run_id}` at {utcnow()}._"
        labels = [l for l in (ttype, "ai-factory") if l in LABEL_COLOURS]
        issue = repo.create_issue(
            title=f"[{ttype.upper()}] {task['title']}"[:250],
            body=body[:60000],
            labels=labels,
        )
        issues.append(
            {
                "number": issue.number,
                "title": task["title"],
                "type": ttype,
                "description": task["description"],
                "acceptance_criteria": criteria,
                "url": issue.html_url,
                "closed": False,
            }
        )

    state.repo_name = repo_name
    state.repo_url = repo.html_url
    state.issues = issues


# =========================================================================== #
#               STAGE 3 - UI GENERATOR (Claude replaces Stitch)               #
# =========================================================================== #


def _split_ui_prompt(ui_item: dict, analysis: dict) -> list[dict]:
    """Split a single UI prompt into parts based on complexity.

    Returns a list of dicts, each with keys: ``page``, ``part_label``,
    ``prompt``, ``part_index``, ``total_parts``.
    """
    page = ui_item.get("page", "Page")
    prompt = ui_item.get("prompt", "")
    word_count = len(prompt.split())

    # ---- extract shared design context from the prompt -------------------- #
    # Look for colour palette, typography, and design-token lines so every
    # sub-prompt keeps them even when the rest is stripped.
    shared_lines: list[str] = []
    for line in prompt.splitlines():
        low = line.lower()
        if any(kw in low for kw in (
            "colour", "color", "palette", "hex", "#",
            "font", "typography", "typeface",
            "spacing", "border-radius", "shadow",
            "design token", "brand",
        )):
            shared_lines.append(line)
    shared_context = "\n".join(shared_lines) if shared_lines else ""

    if word_count <= UI_SPLIT_WORD_THRESHOLD_LOW:
        return [{"page": page, "part_label": "full",
                 "prompt": prompt, "part_index": 1, "total_parts": 1}]

    # Split into logical sections using markdown-style headings or double-newlines.
    sections = re.split(r"\n{2,}|(?=^#{1,3}\s)", prompt, flags=re.MULTILINE)
    sections = [s.strip() for s in sections if s.strip()]

    if word_count <= UI_SPLIT_WORD_THRESHOLD_HIGH or len(sections) < 3:
        # 2-part split: structure + components/interactivity
        mid = len(sections) // 2
        part_a = "\n\n".join(sections[:mid]) if mid else prompt[:len(prompt)//2]
        part_b = "\n\n".join(sections[mid:]) if mid else prompt[len(prompt)//2:]
        parts = [
            {"page": page, "part_label": "layout & structure",
             "prompt": f"SHARED DESIGN CONTEXT:\n{shared_context}\n\nFOCUS: Layout, structure, and page skeleton.\n\n{part_a}",
             "part_index": 1, "total_parts": 2},
            {"page": page, "part_label": "components & interactivity",
             "prompt": f"SHARED DESIGN CONTEXT:\n{shared_context}\n\nFOCUS: Interactive components, forms, and dynamic elements.\n\n{part_b}",
             "part_index": 2, "total_parts": 2},
        ]
    else:
        # 3-part split
        third = len(sections) // 3
        parts = [
            {"page": page, "part_label": "layout & structure",
             "prompt": f"SHARED DESIGN CONTEXT:\n{shared_context}\n\nFOCUS: Top-level layout, navigation, header, footer, and page skeleton.\n\n" + "\n\n".join(sections[:third]),
             "part_index": 1, "total_parts": 3},
            {"page": page, "part_label": "components & content",
             "prompt": f"SHARED DESIGN CONTEXT:\n{shared_context}\n\nFOCUS: Main content area components, cards, lists, media blocks.\n\n" + "\n\n".join(sections[third:2*third]),
             "part_index": 2, "total_parts": 3},
            {"page": page, "part_label": "interactivity & responsive",
             "prompt": f"SHARED DESIGN CONTEXT:\n{shared_context}\n\nFOCUS: Interactive elements, forms, modals, responsive behaviour, animations.\n\n" + "\n\n".join(sections[2*third:]),
             "part_index": 3, "total_parts": 3},
        ]

    return parts


async def _generate_ui_part(
    part: dict,
    tech_stack: dict,
    project_name: str,
) -> dict[str, str]:
    """Generate UI code for one sub-prompt via Claude and return file blocks."""
    stack_str = json.dumps(tech_stack, ensure_ascii=False, indent=2)
    user_content = (
        f"PROJECT: {project_name}\n"
        f"TECH STACK:\n{stack_str}\n\n"
        f"PAGE: {part['page']}\n"
        f"PART {part['part_index']}/{part['total_parts']}: {part['part_label']}\n\n"
        f"VISUAL PROMPT:\n{part['prompt']}\n\n"
        "Generate the code now. Output file blocks only."
    )
    raw = await with_retry(
        lambda uc=user_content: _claude_ui_call(UI_GENERATOR_SYSTEM_PROMPT, uc),
        what=f"UI Generator ({part['page']} - {part['part_label']})",
    )
    return parse_file_blocks(raw)


async def _merge_ui_parts(
    all_parts_files: list[dict[str, str]],
    page_name: str,
    analysis: dict,
) -> dict[str, str]:
    """Send all independently-generated parts to Claude for merge & debug."""
    stack_str = json.dumps(analysis.get("tech_stack", {}), ensure_ascii=False, indent=2)

    # Build a combined view of all parts
    parts_text: list[str] = []
    for idx, files in enumerate(all_parts_files, 1):
        parts_text.append(f"### PART {idx} FILES ###")
        for path, content in sorted(files.items()):
            parts_text.append(f'<file path="{path}">\n{content}</file>')
    combined = "\n\n".join(parts_text)

    user_content = (
        f"PROJECT: {analysis.get('project_name', 'project')}\n"
        f"TECH STACK:\n{stack_str}\n\n"
        f"PAGE: {page_name}\n\n"
        f"The following {len(all_parts_files)} independently-generated code "
        f"sets need to be MERGED into a single cohesive frontend.\n\n"
        f"{combined}\n\n"
        "Merge, deduplicate, debug, and output the final unified file blocks."
    )
    raw = await with_retry(
        lambda uc=user_content: _claude_ui_call(UI_MERGE_SYSTEM_PROMPT, uc),
        what=f"UI Merge ({page_name})",
    )
    return parse_file_blocks(raw)


async def stage_generate_ui(
    state: RunState,
    progress: Callable[[str], Awaitable[None]],
) -> None:
    """Stage 3: Generate frontend UI code from ``ui_prompts`` via Claude.

    Pipeline:
    1. Split complex prompts into smaller parts.
    2. Generate each part concurrently (bounded by UI_MAX_CONCURRENT).
    3. Merge all parts per page via a dedicated Claude merge call.
    4. Add resulting files to ``state.files``.
    """
    ui_prompts = state.analysis.get("ui_prompts") or []
    if not ui_prompts:
        await progress("[3/7] No UI prompts in the specification — skipping UI generation.")
        return

    analysis = state.analysis
    tech_stack = analysis.get("tech_stack", {})
    semaphore = asyncio.Semaphore(UI_MAX_CONCURRENT)
    total_pages = len(ui_prompts)

    async def _bounded_generate(part: dict) -> dict[str, str]:
        async with semaphore:
            return await _generate_ui_part(part, tech_stack, analysis.get("project_name", ""))

    for page_idx, ui_item in enumerate(ui_prompts, 1):
        if not isinstance(ui_item, dict):
            continue
        page_name = ui_item.get("page", f"Page {page_idx}")
        await progress(
            f"[3/7] Generating UI for page {page_idx}/{total_pages}: {page_name}"
        )

        # 1. Split
        parts = _split_ui_prompt(ui_item, analysis)
        log.info(
            "Page '%s' split into %d part(s) (%d words)",
            page_name, len(parts), len(ui_item.get("prompt", "").split()),
        )

        # 2. Generate parts (concurrently if multiple)
        if len(parts) == 1:
            # Single part — no merge needed
            try:
                files = await _bounded_generate(parts[0])
            except PipelineError as exc:
                state.warnings.append(f"UI generation failed for {page_name}: {exc}")
                log.error("UI generation failed for %s: %s", page_name, exc)
                continue
            if not files:
                state.warnings.append(f"UI generation returned no files for {page_name}.")
                continue
        else:
            # Multiple parts — generate concurrently, then merge
            tasks = [_bounded_generate(p) for p in parts]
            try:
                part_results = await asyncio.gather(*tasks, return_exceptions=True)
            except Exception as exc:
                state.warnings.append(f"UI generation failed for {page_name}: {exc}")
                log.error("UI generation failed for %s: %s", page_name, exc)
                continue

            # Collect successful results
            successful_parts: list[dict[str, str]] = []
            for i, result in enumerate(part_results):
                if isinstance(result, Exception):
                    state.warnings.append(
                        f"UI part {i+1}/{len(parts)} failed for {page_name}: {result}"
                    )
                    log.warning("UI part %d failed for %s: %s", i+1, page_name, result)
                elif result:
                    successful_parts.append(result)

            if not successful_parts:
                state.warnings.append(f"All UI parts failed for {page_name}.")
                continue

            # 3. Merge
            await progress(
                f"[3/7] Merging {len(successful_parts)} UI parts for: {page_name}"
            )
            try:
                files = await _merge_ui_parts(successful_parts, page_name, analysis)
            except PipelineError as exc:
                state.warnings.append(f"UI merge failed for {page_name}: {exc}")
                log.error("UI merge failed for %s: %s", page_name, exc)
                # Fall back to unmerged files
                files = {}
                for part_files in successful_parts:
                    files.update(part_files)

            if not files:
                state.warnings.append(f"UI merge returned no files for {page_name}.")
                # Fall back to unmerged files
                for part_files in successful_parts:
                    files.update(part_files)

        # 4. Add to state
        for path, content in files.items():
            if path not in state.files and len(state.files) >= MAX_FILES_PER_PROJECT:
                state.warnings.append(f"File limit reached; dropped UI file {path}.")
                continue
            state.files[path] = content

        log.info(
            "UI generation for '%s': %d files produced", page_name, len(files)
        )

    state.save()
    await progress(
        f"[3/7] UI generation complete — {len([p for p in state.files if p.startswith('src/')])} frontend files generated."
    )


# =========================================================================== #
#                   STAGE 4 - DEVELOPER AGENT (DeepSeek)                      #
# =========================================================================== #

async def _deepseek_call(system: str, user_content: str) -> str:
    response = await deepseek_client.chat.completions.create(
        model=DEVELOPER_MODEL,
        max_tokens=DEVELOPER_MAX_TOKENS,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    )
    return response.choices[0].message.content or ""


def _file_tree(files: dict[str, str]) -> str:
    if not files:
        return "(empty repository)"
    return "\n".join(
        f"- {path} ({len(content.splitlines())} lines)"
        for path, content in sorted(files.items())
    )


async def stage_develop(
    state: RunState,
    progress: Callable[[str], Awaitable[None]],
) -> None:
    """Implement every issue, one at a time, carrying forward the file tree."""
    analysis = state.analysis
    stack = json.dumps(analysis["tech_stack"], ensure_ascii=False, indent=2)

    for index, issue in enumerate(state.issues, start=1):
        await progress(
            f"[4/7] Coding task {index}/{len(state.issues)}: {issue['title']}"
        )
        criteria = "\n".join(f"- {c}" for c in issue.get("acceptance_criteria") or [])
        user_content = (
            f"PROJECT: {analysis['project_name']}\n"
            f"SUMMARY: {analysis.get('summary', '')}\n\n"
            f"TECH STACK:\n{stack}\n\n"
            f"EXISTING FILES IN THE REPOSITORY:\n{_file_tree(state.files)}\n\n"
            f"TASK #{issue['number']} [{issue['type'].upper()}]: {issue['title']}\n\n"
            f"{issue['description']}\n\n"
            + (f"ACCEPTANCE CRITERIA:\n{criteria}\n\n" if criteria else "")
            + "Implement this task now. Output file blocks only."
        )
        try:
            raw = await with_retry(
                lambda uc=user_content: _deepseek_call(DEVELOPER_SYSTEM_PROMPT, uc),
                what=f"Developer agent (task #{issue['number']})",
            )
            produced = parse_file_blocks(raw)
        except PipelineError as exc:
            state.warnings.append(f"Task #{issue['number']} failed: {exc}")
            log.error("Task #%s failed: %s", issue["number"], exc)
            continue

        if not produced:
            state.warnings.append(
                f"Task #{issue['number']} returned no parseable files."
            )
            continue

        for path, content in produced.items():
            if path not in state.files and len(state.files) >= MAX_FILES_PER_PROJECT:
                state.warnings.append(f"File limit reached; dropped {path}.")
                continue
            state.files[path] = content

        issue["files"] = sorted(produced)
        state.save()


# =========================================================================== #
#                           STAGE 5 - QA GATE                                 #
# =========================================================================== #

DEFAULT_GITIGNORE = """\
__pycache__/
*.py[cod]
.env
.venv/
venv/
node_modules/
dist/
build/
*.log
.DS_Store
"""


def static_check(files: dict[str, str]) -> dict[str, str]:
    """Cheap, dependency-free validation. Returns {path: error}."""
    errors: dict[str, str] = {}
    for path, content in files.items():
        suffix = Path(path).suffix.lower()
        try:
            if suffix == ".py":
                ast.parse(content, filename=path)
            elif suffix == ".json":
                json.loads(content)
            elif suffix in (".yml", ".yaml"):
                try:
                    import yaml  # optional dependency
                except ImportError:
                    continue
                yaml.safe_load(content)
        except SyntaxError as exc:
            errors[path] = f"SyntaxError line {exc.lineno}: {exc.msg}"
        except Exception as exc:  # noqa: BLE001
            errors[path] = f"{type(exc).__name__}: {exc}"

        if re.search(r"(TODO: implement|\.\.\. *rest of|<PLACEHOLDER>)", content):
            errors.setdefault(path, "contains unimplemented placeholder content")
    return errors


async def stage_qa(
    state: RunState,
    progress: Callable[[str], Awaitable[None]],
) -> None:
    """Static validation plus one automated repair round, then scaffolding."""
    errors = static_check(state.files)
    if errors:
        await progress(f"[5/7] QA found {len(errors)} problem file(s); repairing…")
        payload = "\n\n".join(
            f"### FILE: {path}\n### ERROR: {err}\n<file path=\"{path}\">\n"
            f"{state.files[path][:20000]}\n</file>"
            for path, err in errors.items()
        )
        try:
            raw = await with_retry(
                lambda: _deepseek_call(REPAIR_SYSTEM_PROMPT, payload),
                what="QA repair",
                attempts=2,
            )
            for path, content in parse_file_blocks(raw).items():
                if path in errors:
                    state.files[path] = content
        except PipelineError as exc:
            state.warnings.append(f"Repair round failed: {exc}")

        remaining = static_check(state.files)
        for path, err in remaining.items():
            state.warnings.append(f"{path}: {err}")

    # --- guaranteed scaffolding ------------------------------------------- #
    if ".gitignore" not in state.files:
        state.files[".gitignore"] = DEFAULT_GITIGNORE

    if not any(p.lower() == "readme.md" for p in state.files):
        state.files["README.md"] = build_readme(state)

    state.files["docs/ANALYSIS.md"] = build_analysis_doc(state)

    has_docker = any(
        Path(p).name.lower() in ("dockerfile", "docker-compose.yml", "docker-compose.yaml")
        for p in state.files
    )
    if not has_docker:
        state.warnings.append(
            "No Dockerfile / docker-compose.yml was produced; deployment is manual."
        )


def build_readme(state: RunState) -> str:
    a = state.analysis
    features = "\n".join(f"- {f}" for f in a.get("features", []) or [])
    stack = "\n".join(f"- **{k}**: {v}" for k, v in (a.get("tech_stack") or {}).items())
    return (
        f"# {a['project_name']}\n\n"
        f"{a.get('summary', '')}\n\n"
        f"## User story\n\n{a.get('user_story', '')}\n\n"
        f"## Features\n\n{features or '- (see docs/ANALYSIS.md)'}\n\n"
        f"## Tech stack\n\n{stack}\n\n"
        "## Running locally\n\n"
        "```bash\ncp .env.example .env   # fill in your values\n"
        "docker compose up -d --build\n```\n\n"
        "## Deployment\n\n"
        "```bash\nssh user@your-server\n"
        f"git clone {state.repo_url}.git\ncd {state.repo_name}\n"
        "cp .env.example .env\ndocker compose up -d --build\n```\n\n"
        "---\n"
        f"_Generated by AI Factory (run `{state.run_id}`) on {utcnow()}._\n"
    )


def build_analysis_doc(state: RunState) -> str:
    a = state.analysis
    lines = [f"# System analysis - {a['project_name']}", "", "## User story", "",
             a.get("user_story", ""), "", "## Feature list", ""]
    lines += [f"- {f}" for f in a.get("features", []) or []]
    lines += ["", "## Tech stack", ""]
    lines += [f"- **{k}**: {v}" for k, v in (a.get("tech_stack") or {}).items()]

    if a.get("data_model"):
        lines += ["", "## Data model", ""]
        for entity in a["data_model"]:
            if not isinstance(entity, dict):
                continue
            lines.append(f"### {entity.get('entity', 'Entity')}")
            lines += [f"- `{f}`" for f in entity.get("fields", []) or []]
            lines.append("")

    lines += ["", "## Tasks", ""]
    for issue in state.issues:
        mark = "x" if issue.get("closed") else " "
        lines.append(f"- [{mark}] #{issue['number']} [{issue['type']}] {issue['title']}")
    lines += ["", "---", f"_AI Factory run `{state.run_id}` - {utcnow()}._", ""]
    return "\n".join(lines)



# =========================================================================== #
#                   STAGE 6 - ATOMIC COMMIT + CLOSE ISSUES                    #
# =========================================================================== #

def stage_push(state: RunState) -> str:
    """One commit for the whole project, via the Git Data API (no local git)."""
    repo = github_client.get_repo(f"{GITHUB_USERNAME}/{state.repo_name}")
    branch = repo.default_branch
    ref = repo.get_git_ref(f"heads/{branch}")
    base_commit = repo.get_git_commit(ref.object.sha)

    elements: list[InputGitTreeElement] = []
    for path, content in sorted(state.files.items()):
        blob = repo.create_git_blob(
            base64.b64encode(content.encode("utf-8")).decode("ascii"), "base64"
        )
        elements.append(
            InputGitTreeElement(path=path, mode="100644", type="blob", sha=blob.sha)
        )

    tree = repo.create_git_tree(elements, base_tree=base_commit.tree)
    message = (
        f"feat: implement {state.analysis['project_name']} via AI Factory\n\n"
        f"Run: {state.run_id}\n"
        f"Files: {len(state.files)}\n"
        f"Tasks: {', '.join('#' + str(i['number']) for i in state.issues)}"
    )
    commit = repo.create_git_commit(message, tree, [base_commit])
    ref.edit(commit.sha)

    for issue in state.issues:
        if not issue.get("files"):
            continue
        try:
            gh_issue = repo.get_issue(issue["number"])
            listing = "\n".join(f"- `{f}`" for f in issue["files"])
            gh_issue.create_comment(
                f"Implemented by AI Factory in commit {commit.sha[:10]}.\n\n"
                f"Files:\n{listing}"
            )
            gh_issue.edit(state="closed")
            issue["closed"] = True
        except GithubException as exc:
            log.warning("Could not close issue #%s: %s", issue["number"], exc)

    return commit.sha


# =========================================================================== #
#                             TELEGRAM LAYER                                  #
# =========================================================================== #

RUN_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_RUNS)
ACTIVE_RUNS: dict[int, RunState] = {}      # user_id -> run
USER_LOCKS: dict[int, asyncio.Lock] = {}


def user_lock(user_id: int) -> asyncio.Lock:
    return USER_LOCKS.setdefault(user_id, asyncio.Lock())


def is_authorized(update: Update) -> bool:
    user = update.effective_user
    return bool(user and user.id in ALLOWED_TELEGRAM_USER_IDS)


async def send(update: Update, text: str) -> None:
    """Plain-text send, chunked. No parse_mode: user content is never trusted."""
    for part in chunk_text(text):
        try:
            await update.effective_message.reply_text(
                part, disable_web_page_preview=False
            )
        except TelegramError as exc:
            log.warning("Telegram send failed: %s", exc)


WELCOME = (
    "AI Factory v3.0\n\n"
    "Send me your software idea in plain language (Persian or English) and I will:\n"
    "  1. analyse it and rewrite it as an English technical specification\n"
    "  2. create a private GitHub repository + one Issue per task\n"
    "  3. generate production-ready frontend UI code (Claude)\n"
    "  4. implement every backend/devops task (DeepSeek)\n"
    "  5. run static QA and an automatic repair round\n"
    "  6. push everything in a single commit and close the issues\n"
    "  7. report back with repo link and deploy instructions\n\n"
    "Commands:\n"
    "  /start  - this message\n"
    "  /status - progress of your current run\n"
    "  /ping   - check that credentials and services are reachable\n\n"
    f"Prompt limit: {MAX_PROMPT_CHARS} characters."
)


async def cmd_start(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        user = update.effective_user
        log.warning("Unauthorized access from %s (%s)", user.id if user else "?", user.username if user else "?")
        await send(update, f"Access denied. Your Telegram ID is {user.id if user else 'unknown'}.")
        return
    await send(update, WELCOME)


async def cmd_status(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    run = ACTIVE_RUNS.get(update.effective_user.id)
    if not run:
        await send(update, "No run in progress. Send me an idea to start one.")
        return
    await send(
        update,
        f"Run {run.run_id}\n"
        f"Stage: {run.stage}\n"
        f"Project: {run.project_name or '-'}\n"
        f"Repo: {run.repo_url or '-'}\n"
        f"Issues: {len(run.issues)}   Files: {len(run.files)}\n"
        f"Warnings: {len(run.warnings)}",
    )


async def cmd_ping(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    lines = []
    try:
        login = await asyncio.to_thread(lambda: github_client.get_user().login)
        lines.append(f"GitHub      OK  (authenticated as {login})")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"GitHub      FAIL ({exc})")
    try:
        await anthropic_client.messages.create(
            model=ANALYST_MODEL, max_tokens=8,
            messages=[{"role": "user", "content": "ping"}],
        )
        lines.append(f"Anthropic   OK  ({ANALYST_MODEL})")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"Anthropic   FAIL ({exc})")
    try:
        await deepseek_client.chat.completions.create(
            model=DEVELOPER_MODEL, max_tokens=8,
            messages=[{"role": "user", "content": "ping"}],
        )
        lines.append(f"DeepSeek    OK  ({DEVELOPER_MODEL})")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"DeepSeek    FAIL ({exc})")
    await send(update, "\n".join(lines))


async def on_message(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        user = update.effective_user
        await send(update, f"Access denied. Your Telegram ID is {user.id if user else 'unknown'}.")
        return

    text = (update.effective_message.text or "").strip()
    if len(text) < 15:
        await send(update, "Please describe the project in a bit more detail (at least 15 characters).")
        return
    if len(text) > MAX_PROMPT_CHARS:
        await send(update, f"That prompt is {len(text)} characters; the limit is {MAX_PROMPT_CHARS}.")
        return

    user_id = update.effective_user.id
    lock = user_lock(user_id)
    if lock.locked():
        await send(update, "A run is already in progress for you. Use /status.")
        return

    async with lock:
        async with RUN_SEMAPHORE:
            await run_pipeline(update, text)


async def run_pipeline(update: Update, raw_prompt: str) -> None:
    state = RunState(
        run_id=f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}",
        user_id=update.effective_user.id,
        chat_id=update.effective_chat.id,
        raw_prompt=raw_prompt,
    )
    ACTIVE_RUNS[state.user_id] = state
    started = time.monotonic()

    async def progress(message: str) -> None:
        log.info("[%s] %s", state.run_id, message)
        await send(update, message)

    try:
        await progress(f"Run {state.run_id} started.\n[1/7] Analysing your request…")
        state.stage = "analysis"
        state.analysis = await stage_analyze(raw_prompt)
        state.project_name = state.analysis["project_name"]
        state.save()

        stack = state.analysis["tech_stack"]
        await progress(
            "[1/7] Analysis complete.\n"
            f"Project: {state.project_name}\n"
            f"Backend: {stack.get('backend', '-')}\n"
            f"Frontend: {stack.get('frontend', '-')}\n"
            f"Database: {stack.get('database', '-')}\n"
            f"Tasks: {len(state.analysis['github_tasks'])}\n"
            f"UI pages: {len(state.analysis.get('ui_prompts') or [])}"
        )

        state.stage = "github"
        await progress("[2/7] Creating repository and issues…")
        await asyncio.to_thread(stage_create_github, state)
        state.save()
        await progress(f"[2/7] Repository ready: {state.repo_url}")

        state.stage = "ui_generation"
        await stage_generate_ui(state, progress)
        state.save()

        state.stage = "development"
        await stage_develop(state, progress)
        if not state.files:
            raise PipelineError("The developer agent produced no usable files.")

        state.stage = "qa"
        await progress(f"[5/7] QA gate on {len(state.files)} files…")
        await stage_qa(state, progress)
        state.dump_sources()
        state.save()

        state.stage = "push"
        await progress(f"[6/7] Pushing {len(state.files)} files…")
        sha = await asyncio.to_thread(stage_push, state)
        state.stage = "done"
        state.save()

        elapsed = int(time.monotonic() - started)
        summary = [
            "[7/7] Done.",
            "",
            f"Repository: {state.repo_url}",
            f"Commit:     {sha[:10]}",
            f"Files:      {len(state.files)}",
            f"Issues:     {sum(1 for i in state.issues if i.get('closed'))}/{len(state.issues)} closed",
            f"Duration:   {elapsed // 60}m {elapsed % 60}s",
            "",
            "Deploy:",
            f"  git clone {state.repo_url}.git",
            f"  cd {state.repo_name}",
            "  cp .env.example .env",
            "  docker compose up -d --build",
        ]
        if state.warnings:
            summary += ["", f"Warnings ({len(state.warnings)}):"]
            summary += [f"  - {w}" for w in state.warnings[:15]]
        await send(update, "\n".join(summary))

    except PipelineError as exc:
        state.stage, state.error = "failed", str(exc)
        state.save()
        log.error("[%s] pipeline error: %s", state.run_id, exc)
        await send(update, f"Run {state.run_id} failed at stage '{state.stage}':\n{exc}")
    except Exception as exc:  # noqa: BLE001
        state.stage, state.error = "failed", repr(exc)
        state.save()
        log.exception("[%s] unexpected error", state.run_id)
        await send(
            update,
            f"Run {state.run_id} hit an unexpected error:\n{type(exc).__name__}: {exc}\n"
            f"Partial state saved in {state.dir}",
        )
    finally:
        ACTIVE_RUNS.pop(state.user_id, None)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.exception("Unhandled telegram error", exc_info=context.error)


# =========================================================================== #
#                                  ENTRYPOINT                                 #
# =========================================================================== #

def main() -> None:
    validate_config()
    build_clients()

    app: Application = (
        ApplicationBuilder()
        .token(TELEGRAM_BOT_TOKEN)
        .concurrent_updates(True)
        .build()
    )
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("ping", cmd_ping))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    app.add_error_handler(on_error)

    log.info("AI Factory v3.0 starting")
    log.info("Analyst model: %s | Developer model: %s", ANALYST_MODEL, DEVELOPER_MODEL)
    log.info("Authorized Telegram IDs: %s", sorted(ALLOWED_TELEGRAM_USER_IDS))
    log.info("Workspace: %s", WORKSPACE)

    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
        stop_signals=(signal.SIGINT, signal.SIGTERM),
    )


if __name__ == "__main__":
    main()
