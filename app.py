"""
SkillGap Coach - an agentic learning and skill-gap agent.

One file. No database, no auth, no vector store, no ML training.
State lives in a small JSON file per learner under ./data/.

Run it:  streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import streamlit as st

# ---------------------------------------------------------------------------
# Config and paths
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ROLES_PATH = APP_DIR / "roles.json"
RESOURCES_PATH = APP_DIR / "resources.json"

def _load_dotenv() -> None:
    """Read .env into the environment without adding a dependency. Real env vars win."""
    env_path = APP_DIR / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


_load_dotenv()

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
# Tried in order only when the chosen model id is rejected (models get renamed).
FALLBACK_MODELS = [
    "gemini-flash-latest",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]
OFFLINE = os.environ.get("LEARNER_AGENT_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def today_iso() -> str:
    return date.today().isoformat()


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text or "learner"


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    tmp.replace(path)


def load_roles() -> dict:
    data = read_json(ROLES_PATH, None)
    if not data or "roles" not in data:
        raise RuntimeError(
            "roles.json is missing or unreadable. Keep roles.json in the same folder as app.py."
        )
    return data


def load_resources() -> list[dict]:
    data = read_json(RESOURCES_PATH, None) or {}
    return data.get("resources", [])


def role_by_id(roles: dict, role_id: str) -> dict | None:
    for role in roles["roles"]:
        if role["id"] == role_id:
            return role
    return None


def resource_by_id(resources: list[dict], resource_id: str) -> dict | None:
    for res in resources:
        if res["id"] == resource_id:
            return res
    return None


def clean_json_text(text: str) -> str:
    """Models sometimes wrap JSON in code fences or chat around it."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in the model response.")
    return text[start : end + 1]


def parse_json_response(text: str) -> dict:
    return json.loads(clean_json_text(text))


# ---------------------------------------------------------------------------
# The model layer: one narrow door, loud errors, no silent fallback
# ---------------------------------------------------------------------------

class LLMError(RuntimeError):
    """Raised when the model cannot be used. Always shown to the learner."""


@dataclass
class LLMClient:
    api_key: str
    model: str = DEFAULT_MODEL
    calls: int = 0
    retries: int = 0
    last_model: str = ""
    _client: Any = field(default=None, repr=False)

    def note(self) -> str:
        """One line for the UI: which model answered, if it was not the one asked for."""
        if not self.last_model or self.last_model == "offline-fixtures":
            return ""
        bits = []
        if self.last_model != self.model:
            bits.append(f"{self.model} was busy")
        if self.retries:
            bits.append(f"{self.retries} retr{'y' if self.retries == 1 else 'ies'}")
        if not bits:
            return ""
        return f"Answered by {self.last_model} (" + ", ".join(bits) + ")"

    def _sdk(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMError(
                "No Gemini API key found. Put GEMINI_API_KEY=your_key in .env, "
                "or paste the key in the sidebar. Get a free key at https://aistudio.google.com/apikey"
            )
        try:
            from google import genai  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise LLMError(
                "The google-genai package is not installed. Run: pip install -r requirements.txt"
            ) from exc
        try:
            self._client = genai.Client(api_key=self.api_key)
        except Exception as exc:  # pragma: no cover
            raise LLMError(f"Could not create the Gemini client: {exc}") from exc
        return self._client

    def _config(self) -> Any:
        wanted = {"response_mime_type": "application/json", "temperature": 0.4}
        try:
            from google.genai import types as genai_types  # type: ignore

            return genai_types.GenerateContentConfig(**wanted)
        except Exception:
            return wanted

    def call_json(self, task: str, prompt: str, context: dict | None = None) -> dict:
        """
        Ask the model for one JSON object.

        A busy model must not kill a demo:
          - 503 / 500 / timeout: one short retry on the same model, then walk the fallback list
          - 429 (free-tier rate limit): switch model immediately, since each model has its own quota
          - retired model id (404): switch model immediately
          - bad key (API_KEY_INVALID): stop at once with a clear message, no retries
        """
        if OFFLINE:
            self.last_model = "offline-fixtures"
            return offline_fixture(task, context or {})

        client = self._sdk()
        self.last_model = ""
        models = [self.model] + [m for m in FALLBACK_MODELS if m != self.model]
        errors: list[str] = []
        saw_transient = False

        for model in models:
            attempt = 0
            while True:
                try:
                    response = client.models.generate_content(
                        model=model, contents=prompt, config=self._config()
                    )
                except Exception as exc:
                    message = str(exc)
                    errors.append(f"{model}: {message[:180]}")
                    if _is_auth_error(message):
                        raise LLMError(_human_error(message)) from exc
                    if _is_model_error(message):
                        break  # this id is retired: try the next model
                    if not _is_transient(message):
                        raise LLMError(_human_error(message)) from exc
                    saw_transient = True
                    delays = _retry_delays(message)
                    if attempt < len(delays):
                        time.sleep(delays[attempt])
                        attempt += 1
                        self.retries += 1
                        continue
                    break  # this model is not coming back: try the next one

                self.calls += 1
                self.last_model = model
                try:
                    return parse_json_response(getattr(response, "text", "") or "")
                except ValueError as exc:
                    raise LLMError(
                        f"{model} answered without valid JSON. Press the button again. Details: {str(exc)[:200]}"
                    ) from exc

        if saw_transient:
            raise LLMError(
                f"Gemini is busy right now ({_short_reason(errors[-1] if errors else '')}). "
                f"Tried {len(models)} model(s) with a retry each. Wait 30-60 seconds and press the button again, "
                "or set the Model field to gemini-3.5-flash-lite."
            )
        raise LLMError(
            "None of these model ids worked: "
            + ", ".join(models)
            + ". Set GEMINI_MODEL in .env to a model your key can use "
            "(see https://ai.google.dev/gemini-api/docs/models). Last error: "
            + (errors[-1] if errors else "")[:300]
        )


def _is_auth_error(message: str) -> bool:
    lowered = message.lower()
    return (
        "api_key_invalid" in lowered
        or "api key not valid" in lowered
        or "unauthenticated" in lowered
        or "permission_denied" in lowered
        or " 401" in lowered
        or " 403" in lowered
    )


def _is_transient(message: str) -> bool:
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in (
            "503",
            "502",
            "500",
            "504",
            "unavailable",
            "high demand",
            "overloaded",
            "resource_exhausted",
            "429",
            "quota",
            "rate limit",
            "deadline exceeded",
            "timeout",
            "timed out",
            "connection reset",
        )
    )


def _retry_delays(message: str) -> tuple[float, ...]:
    """A 503 deserves one quick retry. A 429 does not: switch model instead."""
    lowered = message.lower()
    if "429" in lowered or "resource_exhausted" in lowered or "quota" in lowered or "rate limit" in lowered:
        return ()
    return (2.0,)


def _short_reason(message: str) -> str:
    lowered = message.lower()
    if "429" in lowered or "resource_exhausted" in lowered or "quota" in lowered or "rate limit" in lowered:
        return "429, free-tier rate limit"
    if "503" in lowered or "unavailable" in lowered or "high demand" in lowered or "overloaded" in lowered:
        return "503, high demand"
    return "temporary error"


def _is_model_error(message: str) -> bool:
    lowered = message.lower()
    return "not found" in lowered or "not_found" in lowered or "404" in lowered or "unsupported model" in lowered


def _human_error(message: str) -> str:
    lowered = message.lower()
    if "api_key_invalid" in lowered or "api key not valid" in lowered or "api key" in lowered or "unauthenticated" in lowered or "401" in lowered:
        return (
            "Gemini rejected the API key. Copy the whole key from https://aistudio.google.com/apikey "
            "into .env as GEMINI_API_KEY=... (no quotes, no spaces), or paste it in the sidebar, and save the file. "
            f"Details: {message[:300]}"
        )
    if "quota" in lowered or "429" in lowered or "rate" in lowered:
        return (
            "Free-tier limit hit (429). Wait a minute and try again, or switch to a "
            "lighter model like gemini-3.5-flash-lite. "
            f"Details: {message[:300]}"
        )
    if "permission" in lowered or "403" in lowered:
        return f"Gemini refused the request (403): {message[:300]}"
    return f"Gemini call failed: {message[:400]}"


# ---------------------------------------------------------------------------
# Deterministic domain logic (no model needed - this is what roles.json is for)
# ---------------------------------------------------------------------------

SKILL_ALIASES = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "ts": "javascript",
    "reactjs": "react",
    "react.js": "react",
    "node": "javascript",
    "ml": "scikit-learn",
    "machine learning": "scikit-learn",
    "sklearn": "scikit-learn",
    "pandas library": "pandas",
    "numpy library": "numpy",
    "postgres": "sql",
    "postgresql": "sql",
    "mysql": "sql",
    "sqlite": "sql",
    "git": "git-github",
    "github": "git-github",
    "html": "html-css",
    "css": "html-css",
    "html/css": "html-css",
    "excel": "excel-sheets",
    "google sheets": "excel-sheets",
    "spreadsheets": "excel-sheets",
    "power bi": "power-bi",
    "powerbi": "power-bi",
    "looker studio": "power-bi",
    "rest": "rest-apis",
    "api": "rest-apis",
    "apis": "rest-apis",
    "llm": "llm-apis",
    "gemini": "llm-apis",
    "openai": "llm-apis",
    "prompting": "prompt-engineering",
    "prompts": "prompt-engineering",
    "json": "structured-output",
    "embeddings": "rag",
    "vector search": "rag",
    "deploy": "deployment",
    "hosting": "deployment",
    "docker containers": "docker",
    "unit testing": "pytest",
    "testing": "pytest",
    "torch": "pytorch",
    "figma design": "figma",
    "a/b test": "ab-testing",
    "ab testing": "ab-testing",
    "communication": "communication",
    "data viz": "data-visualisation",
    "visualisation": "data-visualisation",
    "visualization": "data-visualisation",
    "matplotlib": "data-visualisation",
    "devtools": "browser-devtools",
}


def normalise_skill(raw: str) -> str:
    text = (raw or "").strip().lower()
    text = text.replace("&", " and ").replace("/", "/")
    text = re.sub(r"\s+", " ", text)
    if text in SKILL_ALIASES:
        return SKILL_ALIASES[text]
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    if slug in SKILL_ALIASES:
        return SKILL_ALIASES[slug]
    return slug


def skill_catalogue(roles: dict) -> dict[str, str]:
    """id -> display name, built from roles.json plus extra_skills."""
    catalogue: dict[str, str] = {}
    for role in roles["roles"]:
        for skill in role["skills"]:
            catalogue[skill["id"]] = skill["name"]
    for skill in roles.get("extra_skills", []):
        catalogue.setdefault(skill["id"], skill["name"])
    return catalogue


def compute_gaps(role: dict, learner_skills: dict[str, dict]) -> dict:
    """
    Compare the learner's self-rated levels against the role's required levels.
    Pure function: same input, same output, no model involved.
    """
    items = []
    for skill in role["skills"]:
        sid = skill["id"]
        have = int(learner_skills.get(sid, {}).get("level", 0) or 0)
        need = int(skill["level"])
        missing = max(0, need - have)
        priority = round(skill["weight"] * missing / 5, 2)  # 0 .. 5
        if missing >= 2 and skill["weight"] >= 4:
            bucket = "critical"
        elif missing >= 1:
            bucket = "strengthen"
        else:
            bucket = "have"
        items.append(
            {
                "skill_id": sid,
                "name": skill["name"],
                "have": have,
                "need": need,
                "missing": missing,
                "weight": skill["weight"],
                "priority": priority,
                "bucket": bucket,
                "why": skill["why"],
                "source": learner_skills.get(sid, {}).get("source", "self"),
            }
        )
    items.sort(key=lambda row: (-row["priority"], -row["weight"], row["name"]))
    role_ids = {s["id"] for s in role["skills"]}
    extras = [
        {"skill_id": sid, "name": meta.get("name", sid), "level": meta.get("level", 0)}
        for sid, meta in learner_skills.items()
        if sid not in role_ids and int(meta.get("level", 0) or 0) > 0
    ]
    extras.sort(key=lambda row: -int(row["level"]))
    return {
        "role_id": role["id"],
        "role_title": role["title"],
        "computed_at": now_iso(),
        "items": items,
        "extras": extras,
        "critical": [row for row in items if row["bucket"] == "critical"],
        "strengthen": [row for row in items if row["bucket"] == "strengthen"],
        "have": [row for row in items if row["bucket"] == "have"],
        "readiness": readiness_score(items),
    }


def readiness_score(items: list[dict]) -> int:
    """Weighted % of the role's required skill level the learner already covers."""
    total = sum(row["weight"] * row["need"] for row in items) or 1
    covered = sum(row["weight"] * min(row["have"], row["need"]) for row in items)
    return int(round(100 * covered / total))


def pick_resources(resources: list[dict], skill_id: str, limit: int = 2) -> list[str]:
    matches = [res for res in resources if skill_id in res.get("skills", [])]
    matches.sort(key=lambda res: res.get("minutes", 999))
    return [res["id"] for res in matches[:limit]]


def build_plan_skeleton(
    gaps: dict,
    hours_per_week: int,
    weeks: int,
    resources: list[dict],
    start: date | None = None,
) -> dict:
    """
    Deterministic plan frame: which gap gets which week and how many hours.
    The model only fills in objectives, tasks and project ideas afterwards.
    """
    start = start or date.today()
    open_items = [row for row in gaps["items"] if row["missing"] > 0]
    if not open_items:
        open_items = gaps["items"][:1]

    # Hours per gap: priority-weighted, minimum 2h so nothing is a token gesture.
    weights = [max(row["priority"], 0.3) for row in open_items]
    budget = max(hours_per_week, 2) * max(weeks, 1)
    raw = [budget * w / sum(weights) for w in weights]
    allocated = [max(2, int(round(value / 2) * 2)) for value in raw]

    slots: list[dict] = []
    week_no = 1
    hours_left = hours_per_week
    for row, hours in zip(open_items, allocated):
        while hours > 0 and week_no <= weeks:
            take = min(hours, max(hours_left, 2))
            slots.append(
                {
                    "week": week_no,
                    "skill_id": row["skill_id"],
                    "skill": row["name"],
                    "hours": take,
                    "priority": row["priority"],
                    "why": row["why"],
                    "resource_ids": pick_resources(resources, row["skill_id"], 2),
                    "missing": row["missing"],
                }
            )
            hours -= take
            hours_left -= take
            if hours_left < 2:
                week_no += 1
                hours_left = hours_per_week
        if hours_left < 2:
            week_no += 1
            hours_left = hours_per_week

    weeks_out = []
    for week in range(1, weeks + 1):
        items = [slot for slot in slots if slot["week"] == week]
        for index, item in enumerate(items):
            item["id"] = f"w{week}-{item['skill_id']}-{index + 1}"
            item["status"] = "todo"
        weeks_out.append(
            {
                "week": week,
                "theme": _week_theme(items, gaps["role_title"]),
                "hours": sum(item["hours"] for item in items),
                "items": items,
            }
        )
    return {
        "created_at": now_iso(),
        "start_date": start.isoformat(),
        "role_id": gaps["role_id"],
        "role_title": gaps["role_title"],
        "hours_per_week": hours_per_week,
        "weeks": weeks_out,
        "revision": 1,
        "generated_by": "deterministic-skeleton",
    }


def _week_theme(items: list[dict], role_title: str) -> str:
    if not items:
        return "Buffer week - catch up or go deeper on a project"
    names = []
    for item in items:
        if item["skill"] not in names:
            names.append(item["skill"])
    if len(names) == 1:
        return f"{names[0]} for {role_title}"
    return " + ".join(names[:2])


# ---------------------------------------------------------------------------
# The store: one small JSON file per learner
# ---------------------------------------------------------------------------

def store_path(slug: str) -> Path:
    return DATA_DIR / f"{slugify(slug)}.json"


def list_learners() -> list[str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.stem for p in DATA_DIR.glob("*.json"))


def new_state(name: str) -> dict:
    slug = slugify(name)
    return {
        "schema": 1,
        "learner": {"name": name.strip(), "slug": slug, "created_at": now_iso()},
        "profile": {
            "role_id": "",
            "hours_per_week": 8,
            "weeks": 4,
            "goal": "",
            "experience": "Student, Python basics",
            "resume_text": "",
        },
        "skills": {},
        "gaps": None,
        "plan": None,
        "activity": [],
        "agent_log": [],
        "report": None,
        "updated_at": now_iso(),
    }


def load_state(slug: str) -> dict | None:
    data = read_json(store_path(slug), None)
    if not isinstance(data, dict):
        return None
    for key, value in new_state(data.get("learner", {}).get("name", slug)).items():
        data.setdefault(key, value)
    return data


def save_state(state: dict) -> None:
    state["updated_at"] = now_iso()
    write_json(store_path(state["learner"]["slug"]), state)


# ---------------------------------------------------------------------------
# Plan helpers
# ---------------------------------------------------------------------------

def all_items(plan: dict | None) -> list[dict]:
    if not plan:
        return []
    return [item for week in plan.get("weeks", []) for item in week.get("items", [])]


def plan_week(plan: dict | None, today: date | None = None) -> int:
    if not plan:
        return 1
    today = today or date.today()
    try:
        start = date.fromisoformat(plan.get("start_date", today.isoformat()))
    except ValueError:
        start = today
    weeks = max(len(plan.get("weeks", [])), 1)
    return max(1, min(weeks, 1 + (today - start).days // 7))


def find_item(plan: dict, item_id: str) -> dict | None:
    for item in all_items(plan):
        if item.get("id") == item_id:
            return item
    return None


def item_hours(item: dict) -> int:
    try:
        return int(item.get("hours", 2))
    except (TypeError, ValueError):
        return 2


def plan_stats(state: dict, today: date | None = None) -> dict:
    plan = state.get("plan") or {}
    items = all_items(plan)
    done = [item for item in items if item.get("status") == "done"]
    stuck = [item for item in items if item.get("status") == "stuck"]
    deferred = [item for item in items if item.get("status") == "deferred"]
    active = [item for item in items if item.get("status") in {"todo", "stuck"}]
    total_hours = sum(item_hours(item) for item in items)
    done_hours = sum(item_hours(item) for item in done)
    week_no = plan_week(plan, today)
    this_week = [item for week in plan.get("weeks", []) if week["week"] == week_no for item in week["items"]]
    per_skill: dict[str, dict] = {}
    for item in items:
        row = per_skill.setdefault(item["skill"], {"done": 0, "total": 0, "hours": 0})
        row["total"] += 1
        row["hours"] += item_hours(item)
        if item.get("status") == "done":
            row["done"] += 1
    activity = state.get("activity", [])
    logged_minutes = sum(int(entry.get("minutes", 0) or 0) for entry in activity)
    return {
        "total_items": len(items),
        "done_items": len(done),
        "stuck_items": len(stuck),
        "deferred_items": len(deferred),
        "active_items": len(active),
        "percent": int(round(100 * len(done) / len(items))) if items else 0,
        "total_hours": total_hours,
        "done_hours": done_hours,
        "week": week_no,
        "weeks_total": len(plan.get("weeks", [])),
        "this_week_items": len(this_week),
        "this_week_done": len([item for item in this_week if item.get("status") == "done"]),
        "per_skill": per_skill,
        "logged_minutes": logged_minutes,
        "streak_days": streak_days(activity),
        "last_activity": max((entry.get("ts", "") for entry in activity), default=""),
    }


def streak_days(activity: list[dict]) -> int:
    if not activity:
        return 0
    days = sorted({(entry.get("ts") or "")[:10] for entry in activity if entry.get("ts")})
    if not days:
        return 0
    streak, cursor = 0, date.today()
    day_set = set(days)
    if cursor.isoformat() not in day_set:
        cursor = cursor - timedelta(days=1)
    while cursor.isoformat() in day_set:
        streak += 1
        cursor = cursor - timedelta(days=1)
    return streak


# ---------------------------------------------------------------------------
# Model-backed steps. Each one validates what comes back.
# ---------------------------------------------------------------------------

ROLE_JSON_HINT = """Return ONLY a JSON object, no markdown, matching this shape:
{"weeks":[{"week":1,"items":[{"id":"<slot id>","objective":"<one sentence>","tasks":["<3 concrete tasks>"],"project":"<one small project>","resource_ids":["<ids from the allowed list>"]}]}]}"""


def llm_extract_skills(llm: LLMClient, resume_text: str, catalogue: dict[str, str]) -> list[dict]:
    allowed = ", ".join(f"{sid} ({name})" for sid, name in list(catalogue.items()))
    prompt = f"""You are reading a student's resume or skill dump and mapping it to a fixed skill list.

Allowed skill ids: {allowed}

Rules:
- Only use ids from the allowed list. If something is not in the list, ignore it.
- Level 1 = heard of it, 2 = followed a tutorial, 3 = built something small with docs,
  4 = built independently, 5 = could teach it.
- Be conservative. A course listed on a resume is level 2, not 4. A project using it is 3.
- Evidence must quote or paraphrase a specific line from the text.

Resume text:
\"\"\"
{resume_text[:6000]}
\"\"\"

Return ONLY JSON: {{"skills":[{{"skill_id":"<id>","level":<1-5>,"evidence":"<short quote>"}}]}}"""
    payload = llm.call_json("extract_skills", prompt, {"resume_text": resume_text, "catalogue": catalogue})
    out = []
    for row in payload.get("skills", []):
        sid = str(row.get("skill_id", "")).strip()
        if sid not in catalogue:
            continue
        try:
            level = max(1, min(5, int(row.get("level", 2))))
        except (TypeError, ValueError):
            level = 2
        out.append({"skill_id": sid, "name": catalogue[sid], "level": level, "evidence": str(row.get("evidence", ""))[:300]})
    if not out:
        raise LLMError("The model did not map any skill from that text to the fixed skill list. Try pasting a bit more detail.")
    return out


def llm_explain_gaps(llm: LLMClient, role: dict, gaps: dict) -> dict:
    top = [row for row in gaps["items"] if row["missing"] > 0][:4]
    lines = "\n".join(
        f"- {row['skill_id']} ({row['name']}): has {row['have']}/5, needs {row['need']}/5, weight {row['weight']}/5. Role reason: {row['why']}"
        for row in top
    )
    prompt = f"""You are a career coach for a student targeting: {role['title']}.
The gap numbers below are computed from a fixed skills file. Do not change them, do not add skills.

{lines}

For each skill id above, write:
- why_it_matters: 2 sentences, specific to this role, no generic motivation.
- first_step: one action they could do in the next 90 minutes.

Return ONLY JSON: {{"summary":"<2 sentences on where they stand>","items":[{{"skill_id":"<id>","why_it_matters":"...","first_step":"..."}}]}}"""
    payload = llm.call_json("gap_explain", prompt, {"role": role, "gaps": gaps})
    known = {row["skill_id"] for row in top}
    items = [row for row in payload.get("items", []) if row.get("skill_id") in known]
    if not items:
        raise LLMError("The model returned no usable gap explanations. Try again.")
    return {"summary": str(payload.get("summary", ""))[:600], "items": items, "generated_at": now_iso()}


def llm_write_plan(llm: LLMClient, role: dict, gaps: dict, profile: dict, skeleton: dict, resources: list[dict]) -> dict:
    slots = []
    for week in skeleton["weeks"]:
        for item in week["items"]:
            slots.append(
                {
                    "id": item["id"],
                    "week": week["week"],
                    "skill_id": item["skill_id"],
                    "skill": item["skill"],
                    "hours": item["hours"],
                    "gap": f"{item['missing']} level(s) short",
                    "allowed_resource_ids": item["resource_ids"],
                }
            )
    if not slots:
        raise LLMError("Nothing to plan: no open gaps for this role.")
    allowed_resources = sorted({rid for slot in slots for rid in slot["allowed_resource_ids"]})
    prompt = f"""You write a short, realistic study plan for a student.

Target role: {role['title']}
Learner: {profile.get('experience','')}. Goal in their words: {profile.get('goal','not given')}
Time available: {skeleton['hours_per_week']} hours per week, {len(skeleton['weeks'])} weeks.
This is a student with limited time. Tasks must fit in the hours given. No "learn all of X".

Plan slots (fixed - one entry per slot id, same week, same hours):
{json.dumps(slots, indent=2)}

Allowed resource ids (choose only from here, per slot): {allowed_resources}

For each slot write:
- objective: one sentence, observable ("Build a ... that ..."), not "understand X".
- tasks: exactly 3 short concrete tasks that fit the hours.
- project: one small artefact they can show someone, doable in the hours.
- resource_ids: 1-2 ids from that slot's allowed_resource_ids.

{ROLE_JSON_HINT}"""
    payload = llm.call_json("plan", prompt, {"role": role, "gaps": gaps, "skeleton": skeleton, "resources": resources})
    by_id: dict[str, dict] = {}
    for week in payload.get("weeks", []):
        for row in week.get("items", []):
            if isinstance(row, dict) and row.get("id"):
                by_id[str(row["id"])] = row
    resource_ids = {res["id"] for res in resources}
    filled = 0
    for week in skeleton["weeks"]:
        for item in week["items"]:
            row = by_id.get(item["id"], {})
            objective = str(row.get("objective", "")).strip()
            tasks = [str(task).strip() for task in row.get("tasks", []) if str(task).strip()][:4]
            project = str(row.get("project", "")).strip()
            picks = [rid for rid in row.get("resource_ids", []) if rid in resource_ids and rid in item["resource_ids"]]
            item["objective"] = objective or f"Close the {item['skill']} gap for {role['title']}"
            item["tasks"] = tasks or [
                f"Spend {max(item['hours'] - 1, 1)}h on the first resource for {item['skill']}",
                f"Write 5 lines of notes on what {item['skill']} is for",
                "Build the smallest version you can run",
            ]
            item["project"] = project or f"A small {item['skill']} artefact you can show"
            item["resource_ids"] = picks or item["resource_ids"]
            if objective and tasks:
                filled += 1
    if filled == 0:
        raise LLMError("The model did not return a usable plan. Nothing was saved. Try again.")
    skeleton["generated_by"] = f"gemini ({llm.model})" if not OFFLINE else "offline demo fixtures"
    skeleton["filled_slots"] = filled
    return skeleton


def llm_replan_objective(llm: LLMClient, item: dict, reason: str, hours_left: int, resources: list[dict]) -> dict:
    allowed = item.get("resource_ids", [])
    prompt = f"""A learner is stuck on one plan objective and needs it broken down.

Objective: {item['objective']}
Skill: {item['skill']}
Planned hours: {item['hours']}
They said: "{reason}"
Hours they can still give it this week: {hours_left}
Allowed resource ids: {allowed}

Break it into 2-3 smaller steps that each take 30-60 minutes and can be started today.
Do not repeat the original objective as step 1. No motivation talk.

Return ONLY JSON: {{"diagnosis":"<one sentence on why they are stuck>","steps":[{{"objective":"<small, concrete>","tasks":["<2 tasks>"],"hours":<1-2>,"resource_ids":["<id from allowed>"]}}]}}"""
    payload = llm.call_json("replan", prompt, {"item": item, "reason": reason, "hours_left": hours_left, "resources": resources})
    steps = payload.get("steps", [])
    clean = []
    for step in steps[:3]:
        if not isinstance(step, dict):
            continue
        objective = str(step.get("objective", "")).strip()
        if not objective:
            continue
        tasks = [str(task).strip() for task in step.get("tasks", []) if str(task).strip()][:3]
        picks = [rid for rid in step.get("resource_ids", []) if rid in allowed]
        try:
            hours = max(1, min(3, int(step.get("hours", 1))))
        except (TypeError, ValueError):
            hours = 1
        clean.append({"objective": objective, "tasks": tasks or ["Do the smallest first step", "Write down what blocked you"], "hours": hours, "resource_ids": picks or allowed[:1]})
    if not clean:
        raise LLMError("The model did not return usable smaller steps. Nothing changed.")
    return {"diagnosis": str(payload.get("diagnosis", ""))[:300], "steps": clean}


def llm_progress_report(llm: LLMClient, state: dict, stats: dict) -> dict:
    items = all_items(state.get("plan"))
    done = [f"- {item['skill']}: {item['objective']}" for item in items if item.get("status") == "done"]
    open_items = [f"- {item['skill']}: {item['objective']}" for item in items if item.get("status") in {"todo", "stuck"}]
    stuck = [f"- {item['skill']}: {item['objective']} ({item.get('stuck_reason','')})" for item in items if item.get("status") == "stuck"]
    log = [f"- {entry['ts'][:10]} {entry['action']}: {entry['reason']}" for entry in state.get("agent_log", [])[-6:]]
    prompt = f"""Write a short progress report for a learner, in plain English, second person ("you").

Target role: {(state.get('gaps') or {}).get('role_title','')}
Numbers (do not invent different ones): {json.dumps({k: v for k, v in stats.items() if k != 'per_skill'})}
Completed: {chr(10).join(done) or 'nothing yet'}
Still open: {chr(10).join(open_items) or 'nothing'}
Stuck: {chr(10).join(stuck) or 'nothing'}
Recent agent actions: {chr(10).join(log) or 'none'}

Return ONLY JSON:
{{"headline":"<one honest sentence>","wins":["<2-3 bullets>"],"watch_outs":["<1-2 bullets>"],"next_week":["<2-3 concrete actions>"]}}
No hype, no invented numbers, no generic encouragement."""
    payload = llm.call_json("report", prompt, {"state": state, "stats": stats})
    return {
        "headline": str(payload.get("headline", ""))[:300],
        "wins": [str(x)[:300] for x in payload.get("wins", [])][:4],
        "watch_outs": [str(x)[:300] for x in payload.get("watch_outs", [])][:3],
        "next_week": [str(x)[:300] for x in payload.get("next_week", [])][:4],
        "generated_at": now_iso(),
    }


# ---------------------------------------------------------------------------
# The agent loop: read state -> decide -> change state -> log why
# ---------------------------------------------------------------------------

def agent_tick(state: dict, llm: LLMClient | None = None, today: date | None = None) -> dict:
    """
    One pass of the agent loop over the saved state.

    It is a loop over stored state, not a chat prompt:
      1. stuck objective  -> ask the model for smaller steps, replace it, keep the week honest
      2. overdue item     -> roll it into the current week
      3. behind on hours  -> defer the lowest-priority item instead of pretending
      4. silent 3+ days   -> log the single smallest next action
      5. everything done  -> close the sprint
    Every action is appended to agent_log with the reason, so the learner can see why.
    """
    plan = state.get("plan")
    if not plan or not all_items(plan):
        return {"actions": [], "summary": "No plan yet, so the agent has nothing to check."}

    today = today or date.today()
    week_no = plan_week(plan, today)
    actions: list[dict] = []

    # 1. Re-plan stuck objectives
    for item in list(all_items(plan)):
        if item.get("status") != "stuck":
            continue
        reason = item.get("stuck_reason") or "learner said they are stuck"
        if llm is None:
            actions.append({"ts": now_iso(), "action": "needs_model", "reason": "A stuck objective needs the model to break it down.", "item_ids": [item["id"]]})
            continue
        try:
            result = llm_replan_objective(llm, item, reason, item_hours(item), load_resources())
        except LLMError as exc:
            actions.append({"ts": now_iso(), "action": "replan_failed", "reason": str(exc)[:300], "item_ids": [item["id"]]})
            continue
        week = next((w for w in plan["weeks"] if w["week"] == item.get("week")), plan["weeks"][week_no - 1])
        new_items = []
        for index, step in enumerate(result["steps"], start=1):
            new_items.append(
                {
                    "id": f"{item['id']}-r{index}",
                    "skill_id": item["skill_id"],
                    "skill": item["skill"],
                    "week": week["week"],
                    "hours": step["hours"],
                    "objective": step["objective"],
                    "tasks": step["tasks"],
                    "project": "",
                    "resource_ids": step["resource_ids"],
                    "priority": item.get("priority", 1),
                    "why": item.get("why", ""),
                    "missing": item.get("missing", 1),
                    "status": "todo",
                    "replanned_from": item["id"],
                    "stuck_reason": "",
                }
            )
        position = week["items"].index(item) + 1
        week["items"][position:position] = new_items
        item["status"] = "replanned"
        item["replan_note"] = result["diagnosis"]
        plan["revision"] = int(plan.get("revision", 1)) + 1
        actions.append(
            {
                "ts": now_iso(),
                "action": "replan_stuck",
                "reason": f"Stuck on '{item['objective'][:80]}'. Diagnosis: {result['diagnosis'][:160]}",
                "item_ids": [item["id"]] + [row["id"] for row in new_items],
            }
        )

    # 2. Roll overdue items forward
    moved = []
    for week in plan["weeks"]:
        if week["week"] >= week_no:
            continue
        keep = []
        for item in week["items"]:
            if item.get("status") == "todo":
                item["week"] = week_no
                item["rolled_from"] = week["week"]
                plan["weeks"][week_no - 1]["items"].append(item)
                moved.append(item["id"])
            else:
                keep.append(item)
        week["items"] = keep
    if moved:
        actions.append({"ts": now_iso(), "action": "roll_forward", "reason": f"{len(moved)} unfinished item(s) from an earlier week moved into week {week_no}.", "item_ids": moved})

    # 3. Behind on hours -> defer the least important item
    stats = plan_stats(state, today)
    # Pace is measured against the calendar, not against what survived the roll-forward:
    # by the end of week N the learner should have put in roughly N-1 weeks of hours.
    expected = min(stats["total_hours"], int(plan.get("hours_per_week", 8)) * (week_no - 1))
    if week_no > 1 and expected and stats["done_hours"] < 0.6 * expected:
        current = plan["weeks"][week_no - 1]["items"]
        open_now = [item for item in current if item.get("status") == "todo"]
        if len(open_now) >= 2:
            victim = min(open_now, key=lambda item: (item.get("priority", 0), item_hours(item)))
            victim["status"] = "deferred"
            victim["deferred_reason"] = f"Behind pace: {stats['done_hours']}h done against {expected}h planned."
            actions.append({"ts": now_iso(), "action": "reduce_scope", "reason": f"Behind pace ({stats['done_hours']}h done of {expected}h planned). Deferred '{victim['objective'][:80]}' instead of overloading the week.", "item_ids": [victim["id"]]})

    # 4. Silence nudge
    last = stats["last_activity"]
    if last:
        try:
            gap_days = (today - date.fromisoformat(last[:10])).days
        except ValueError:
            gap_days = 0
        if gap_days >= 3:
            nxt = next((item for item in all_items(plan) if item.get("status") in {"todo", "stuck"}), None)
            if nxt:
                actions.append({"ts": now_iso(), "action": "nudge", "reason": f"No activity logged for {gap_days} days. Smallest next action: {nxt['objective'][:100]}", "item_ids": [nxt["id"]]})

    # 5. Sprint complete
    remaining = [item for item in all_items(plan) if item.get("status") in {"todo", "stuck"}]
    if not remaining:
        actions.append({"ts": now_iso(), "action": "plan_complete", "reason": "Every objective is done or deferred. Re-run gap analysis and generate the next plan.", "item_ids": []})

    state.setdefault("agent_log", []).extend(actions)
    save_state(state)
    summary = "Agent check finished. " + ("; ".join(action["action"] for action in actions) if actions else "Nothing needed changing.")
    return {"actions": actions, "summary": summary}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def build_report(state: dict, llm: LLMClient | None = None) -> dict:
    stats = plan_stats(state)
    gaps = state.get("gaps") or {}
    lines = [
        f"# Progress report - {state['learner']['name']}",
        "",
        f"Target role: **{gaps.get('role_title','not set')}**  ",
        f"Generated: {now_iso()[:16].replace('T',' ')}  ",
        f"Plan week: {stats['week']} of {stats['weeks_total']}  ",
        f"Objectives done: {stats['done_items']}/{stats['total_items']} ({stats['percent']}%)  ",
        f"Hours logged by learner: {stats['logged_minutes']//60}h {stats['logged_minutes']%60}m  ",
        f"Current streak: {stats['streak_days']} day(s)",
        "",
        "## Skills",
    ]
    for skill, row in sorted(stats["per_skill"].items(), key=lambda kv: -kv[1]["total"]):
        lines.append(f"- {skill}: {row['done']}/{row['total']} objectives done")
    items = all_items(state.get("plan"))
    done = [item for item in items if item.get("status") == "done"]
    open_items = [item for item in items if item.get("status") in {"todo", "stuck"}]
    deferred = [item for item in items if item.get("status") == "deferred"]
    lines += ["", "## What you finished"]
    lines += [f"- [{item['skill']}] {item['objective']}" for item in done] or ["- Nothing marked done yet."]
    lines += ["", "## Still open"]
    lines += [f"- [{item['skill']}] {item['objective']}" for item in open_items] or ["- Nothing open."]
    if deferred:
        lines += ["", "## Deliberately dropped"]
        lines += [f"- [{item['skill']}] {item['objective']} ({item.get('deferred_reason','')})" for item in deferred]
    lines += ["", "## What the agent changed and why"]
    for entry in state.get("agent_log", [])[-8:]:
        lines.append(f"- {entry['ts'][:16].replace('T',' ')} - {entry['action']}: {entry['reason']}")
    report = {"markdown": "\n".join(lines), "narrative": None, "stats": stats}
    if llm is not None:
        try:
            report["narrative"] = llm_progress_report(llm, state, stats)
        except LLMError as exc:
            report["narrative"] = {"error": str(exc)}
    return report


# ---------------------------------------------------------------------------
# Offline demo fixtures (only used when LEARNER_AGENT_OFFLINE=1, always labelled)
# ---------------------------------------------------------------------------

PLAN_TEMPLATES = {
    "objective": "Build a small working example of {skill} and be able to explain each part out loud.",
    "tasks": [
        "Read the first resource end to end, typing every example yourself",
        "Break it, then fix the error without copying an answer",
        "Write 5 lines of notes: what it is for, when you would reach for it, what confused you",
    ],
    "project": "One {skill} artefact you can open in front of someone and walk through in 60 seconds",
}


def offline_fixture(task: str, ctx: dict) -> dict:
    """Canned, input-aware responses so the app can be demoed without an API key."""
    if task == "extract_skills":
        text = (ctx.get("resume_text") or "").lower()
        catalogue = ctx.get("catalogue", {})
        found = []
        for sid, name in catalogue.items():
            needle = name.lower()
            if needle and needle in text:
                found.append({"skill_id": sid, "level": 2, "evidence": f"mentioned: {name}"})
        if not found:
            found = [{"skill_id": "python", "level": 3, "evidence": "demo fixture"}]
        return {"skills": found[:8]}
    if task == "gap_explain":
        role = ctx.get("role", {})
        gaps = ctx.get("gaps", {})
        top = [row for row in gaps.get("items", []) if row["missing"] > 0][:4]
        return {
            "summary": f"{len(top)} of the required skills for {role.get('title','the role')} are below the expected level.",
            "items": [
                {
                    "skill_id": row["skill_id"],
                    "why_it_matters": f"{row['name']} is weighted {row['weight']}/5 for this role. {row['why']}",
                    "first_step": f"Spend 90 minutes on the first {row['name']} resource and make one small thing run.",
                }
                for row in top
            ],
        }
    if task == "plan":
        skeleton = ctx.get("skeleton", {})
        resources = {res["id"]: res for res in ctx.get("resources", [])}
        out = {"weeks": []}
        for week in skeleton.get("weeks", []):
            items = []
            for item in week.get("items", []):
                skill = item["skill"]
                items.append(
                    {
                        "id": item["id"],
                        "objective": PLAN_TEMPLATES["objective"].format(skill=skill),
                        "tasks": [t.format(skill=skill) for t in PLAN_TEMPLATES["tasks"]],
                        "project": PLAN_TEMPLATES["project"].format(skill=skill),
                        "resource_ids": item["resource_ids"][:2],
                    }
                )
            out["weeks"].append({"week": week["week"], "items": items})
        return out
    if task == "replan":
        item = ctx.get("item", {})
        skill = item.get("skill", "this skill")
        return {
            "diagnosis": f"The objective for {skill} was too big to start with.",
            "steps": [
                {"objective": f"Reproduce the smallest {skill} example from the resource, line by line", "tasks": ["Type it, do not copy-paste", "Note the first line you did not understand"], "hours": 1, "resource_ids": item.get("resource_ids", [])[:1]},
                {"objective": f"Change one thing in the {skill} example and predict what happens first", "tasks": ["Write the prediction down", "Run it and compare"], "hours": 1, "resource_ids": []},
                {"objective": f"Explain {skill} in 5 bullet points to a friend or to a rubber duck", "tasks": ["Write the bullets", "Fix the one you could not explain"], "hours": 1, "resource_ids": []},
            ],
        }
    if task == "report":
        stats = ctx.get("stats", {})
        return {
            "headline": f"{stats.get('done_items',0)} of {stats.get('total_items',0)} objectives done, week {stats.get('week',1)} of {stats.get('weeks_total',1)}.",
            "wins": ["You logged activity on more than one day, which is what the streak measures.", "The plan survived a re-plan without losing the week."],
            "watch_outs": ["Hours logged are behind the hours planned." if stats.get("done_hours", 0) * 60 > stats.get("logged_minutes", 0) else "Nothing alarming yet."],
            "next_week": ["Finish the objective marked todo in the current week.", "Log what you did, even in one line."],
        }
    raise LLMError(f"Offline mode has no fixture for '{task}'.")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

import pandas as pd  # noqa: E402  (streamlit already ships it)

LEVEL_LABELS = {
    0: "0 - don't know it",
    1: "1 - heard of it",
    2: "2 - followed a tutorial",
    3: "3 - built something with docs",
    4: "4 - build it independently",
    5: "5 - could teach it",
}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1180px;}
.hero {background: linear-gradient(100deg, #0f172a 0%, #1e3a5f 55%, #14532d 100%);
       color: #f8fafc; padding: 22px 26px; border-radius: 16px; margin-bottom: 18px;}
.hero h1 {font-size: 1.65rem; margin: 0 0 6px 0; letter-spacing: -0.02em;}
.hero p {margin: 0; opacity: .86; font-size: .95rem;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.74rem;
       font-weight:600; letter-spacing:.02em; margin-right:6px;}
.pill-critical {background:#fee2e2; color:#991b1b;}
.pill-strengthen {background:#fef3c7; color:#92400e;}
.pill-have {background:#dcfce7; color:#166534;}
.card {border:1px solid #e2e8f0; border-radius:12px; padding:14px 16px; margin-bottom:10px; background:#fff;}
.card h4 {margin:0 0 6px 0; font-size:.98rem;}
.muted {color:#64748b; font-size:.84rem;}
.obj-done {text-decoration: line-through; color:#64748b;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def pill(bucket: str) -> str:
    label = {"critical": "critical gap", "strengthen": "strengthen", "have": "covered"}.get(bucket, bucket)
    return f'<span class="pill pill-{bucket}">{label}</span>'


def read_env_file() -> dict:
    env_path = APP_DIR / ".env"
    values = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def current_api_key() -> str:
    return (
        st.session_state.get("api_key")
        or os.environ.get("GEMINI_API_KEY", "")
        or os.environ.get("GOOGLE_API_KEY", "")
        or read_env_file().get("GEMINI_API_KEY", "")
    )


def get_llm() -> LLMClient | None:
    """Returns a client, or None when there is no key. Callers show the reason."""
    key = current_api_key()
    if not key and not OFFLINE:
        return None
    return LLMClient(api_key=key, model=st.session_state.get("model") or DEFAULT_MODEL)


def need_llm() -> LLMClient | None:
    llm = get_llm()
    if llm is None:
        st.error(
            "This step needs the Gemini API. Paste a free key in the sidebar "
            "(https://aistudio.google.com/apikey) or put GEMINI_API_KEY in your .env file. "
            "The gap analysis below works without a key because it comes from roles.json."
        )
        return None
    return llm


def show_model_note(client: LLMClient | None) -> None:
    """Small inline note after an AI step: which model actually answered, and why not the first one."""
    note = client.note() if client else ""
    st.session_state.model_note = note
    if note:
        st.caption(note)


def sidebar() -> tuple[dict | None, LLMClient | None]:
    with st.sidebar:
        st.markdown("### SkillGap Coach")
        learners = list_learners()
        options = learners + ["+ New learner"]
        current = st.session_state.get("state")
        index = options.index(current["learner"]["slug"]) if current and current["learner"]["slug"] in learners else 0
        picked = st.selectbox("Learner", options, index=index)
        if picked == "+ New learner":
            name = st.text_input("Name", value="", placeholder="Your name")
            if st.button("Create profile", width="stretch") and name.strip():
                state = new_state(name)
                save_state(state)
                st.session_state.state = state
                st.rerun()
        elif current is None or current["learner"]["slug"] != picked:
            loaded = load_state(picked)
            if loaded:
                st.session_state.state = loaded
                st.rerun()

        st.divider()
        st.markdown("**Gemini key**")
        st.text_input(
            "API key (kept in this session only)",
            type="password",
            key="api_key",
            placeholder="AIza... or leave blank to use .env",
            help="Never hardcoded and never written to the learner file. Get a free key at aistudio.google.com/apikey",
        )
        st.text_input("Model", key="model", value=st.session_state.get("model") or DEFAULT_MODEL)
        st.caption("If Gemini is busy, switch the Model field to gemini-3.5-flash-lite")
        if OFFLINE:
            st.warning("OFFLINE DEMO MODE: model replies are canned fixtures, not Gemini. Unset LEARNER_AGENT_OFFLINE to use the real API.")
        elif not current_api_key():
            st.info("No key yet: profile, skills and gap analysis still work. Plan, re-plan and report need the key.")

        st.divider()
        state = st.session_state.get("state")
        if state and state.get("plan"):
            stats = plan_stats(state)
            st.markdown(f"**Week {stats['week']} of {stats['weeks_total']}**")
            st.progress(stats["percent"] / 100 if stats["percent"] else 0.0, text=f"{stats['percent']}% of objectives done")
        st.caption("State is saved to data/<learner>.json after every change.")
    return st.session_state.get("state"), get_llm()


# ---------------------------------------------------------------------------
# Screen 1: Profile
# ---------------------------------------------------------------------------

def screen_profile(state: dict, llm: LLMClient | None, roles: dict, resources: list[dict]) -> None:
    hero(
        "Your profile",
        "What you know today and what you are aiming at. Everything after this is computed from roles.json, not guessed by a model.",
    )
    profile = state["profile"]
    role_titles = {role["id"]: role["title"] for role in roles["roles"]}
    role_ids = list(role_titles)

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("Target")
        role_id = st.selectbox(
            "Target role",
            role_ids,
            index=role_ids.index(profile["role_id"]) if profile.get("role_id") in role_ids else 0,
            format_func=lambda rid: role_titles[rid],
        )
        role = role_by_id(roles, role_id) or roles["roles"][0]
        st.caption(role["summary"])
        experience_options = ["Student, Python basics", "Student, some projects", "Final year / internship ready", "Working, switching fields"]
        stored_experience = profile.get("experience", experience_options[0])
        experience = st.selectbox(
            "Where you are right now",
            experience_options,
            index=experience_options.index(stored_experience) if stored_experience in experience_options else 0,
        )
        col_a, col_b = st.columns(2)
        with col_a:
            hours = st.slider("Hours per week", 2, 30, int(profile.get("hours_per_week", 8)), 1)
        with col_b:
            weeks = st.slider("Plan length (weeks)", 2, 8, int(profile.get("weeks", 4)), 1)
        goal = st.text_area(
            "Your goal in one line",
            value=profile.get("goal", ""),
            placeholder="e.g. get an AI/ML internship by June, or ship one portfolio project I can show",
            height=80,
        )

    with right:
        st.subheader("Skills you already have")
        st.caption("Rate yourself honestly. 0 = never used it. The gap math uses these numbers directly.")
        skills = dict(state.get("skills", {}))
        for skill in role["skills"]:
            sid = skill["id"]
            current = int(skills.get(sid, {}).get("level", 0) or 0)
            value = st.slider(skill["name"], 0, 5, current, key=f"skill-{state['learner']['slug']}-{sid}")
            if value != current:
                if value == 0:
                    skills.pop(sid, None)
                else:
                    skills[sid] = {"name": skill["name"], "level": value, "source": skills.get(sid, {}).get("source", "self")}
        extra_names = [skill["name"] for skill in roles.get("extra_skills", [])]
        extras_picked = st.multiselect(
            "Other things you know (not required by this role, but they count in your report)",
            extra_names,
            default=[row["name"] for row in state.get("skills", {}).values() if row.get("name") in extra_names],
        )
        catalogue = skill_catalogue(roles)
        name_to_id = {name: sid for sid, name in catalogue.items()}
        for name in extras_picked:
            sid = name_to_id.get(name, normalise_skill(name))
            if sid not in {skill["id"] for skill in role["skills"]}:
                skills.setdefault(sid, {"name": name, "level": 3, "source": "self"})

    st.divider()
    st.subheader("Resume / skill dump")
    st.caption("Paste your resume text, or upload a .txt or .pdf. The model maps it onto the fixed skill list and suggests levels. It cannot invent skills.")
    resume_text = st.text_area("Resume text", value=profile.get("resume_text", ""), height=140, placeholder="Paste anything: resume, LinkedIn summary, project list, college coursework.")
    uploaded = st.file_uploader("Or upload a file", type=["txt", "md", "pdf"])
    if uploaded is not None and not profile.get("resume_text"):
        try:
            if uploaded.name.lower().endswith(".pdf"):
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(uploaded.read()))
                resume_text = "\n".join((page.extract_text() or "") for page in reader.pages)
            else:
                resume_text = uploaded.read().decode("utf-8", errors="ignore")
            st.success(f"Read {len(resume_text)} characters from {uploaded.name}.")
        except Exception as exc:
            st.error(f"Could not read that file: {exc}")

    col_extract, col_save = st.columns([1, 1])
    with col_extract:
        if st.button("Extract skills from this text", width="stretch"):
            client = need_llm()
            if client:
                if len(resume_text.strip()) < 40:
                    st.warning("Paste a bit more text first (at least a few lines).")
                else:
                    with st.spinner("Reading your text against the fixed skill list..."):
                        try:
                            found = llm_extract_skills(client, resume_text, catalogue)
                            show_model_note(client)
                            for row in found:
                                existing = skills.get(row["skill_id"], {})
                                if int(existing.get("level", 0)) < row["level"]:
                                    skills[row["skill_id"]] = {"name": row["name"], "level": row["level"], "source": "resume", "evidence": row["evidence"]}
                            st.session_state.resume_found = found
                            st.session_state.state["skills"] = skills
                            st.session_state.state["profile"]["resume_text"] = resume_text
                            save_state(st.session_state.state)
                            st.success(f"Mapped {len(found)} skills. Review the sliders above, then save.")
                            st.rerun()
                        except LLMError as exc:
                            st.error(str(exc))
    with col_save:
        if st.button("Save profile", type="primary", width="stretch"):
            state["profile"].update(
                {
                    "role_id": role_id,
                    "hours_per_week": hours,
                    "weeks": weeks,
                    "goal": goal,
                    "experience": experience,
                    "resume_text": resume_text,
                }
            )
            state["skills"] = skills
            state["gaps"] = compute_gaps(role, skills)
            save_state(state)
            st.session_state.state = state
            st.success("Saved. Gap analysis recomputed from roles.json.")
            st.rerun()

    found = st.session_state.get("resume_found")
    if found:
        with st.expander(f"Last resume extraction ({len(found)} skills)", expanded=False):
            st.dataframe(pd.DataFrame(found)[["name", "level", "evidence"]], width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Screen 2: Gaps
# ---------------------------------------------------------------------------

def screen_gaps(state: dict, llm: LLMClient | None, roles: dict, resources: list[dict]) -> None:
    hero(
        "Skill gaps",
        "Computed by set difference against roles.json, then explained by the model. The numbers never come from the model.",
    )
    profile = state["profile"]
    role = role_by_id(roles, profile.get("role_id", ""))
    if not role:
        st.info("Pick a target role on the Profile screen first.")
        return
    gaps = state.get("gaps") or compute_gaps(role, state.get("skills", {}))
    state["gaps"] = gaps

    top = st.columns(4)
    top[0].metric("Readiness", f"{gaps['readiness']}%", help="Weighted share of the role's required skill level you already cover.")
    top[1].metric("Critical gaps", len(gaps["critical"]))
    top[2].metric("To strengthen", len(gaps["strengthen"]))
    top[3].metric("Covered", len(gaps["have"]))

    rows = []
    for row in gaps["items"]:
        rows.append(
            {
                "Skill": row["name"],
                "You": row["have"],
                "Needed": row["need"],
                "Gap": row["missing"],
                "Weight": row["weight"],
                "Priority": row["priority"],
                "Status": {"critical": "critical gap", "strengthen": "strengthen", "have": "covered"}[row["bucket"]],
                "Source": row["source"],
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        column_config={
            "You": st.column_config.ProgressColumn("You", min_value=0, max_value=5, format="%d"),
            "Needed": st.column_config.NumberColumn("Needed", width="small"),
            "Gap": st.column_config.NumberColumn("Gap", width="small"),
            "Weight": st.column_config.NumberColumn("Weight", width="small"),
            "Priority": st.column_config.NumberColumn("Priority", format="%.2f", width="small"),
        },
    )

    open_rows = [row for row in gaps["items"] if row["missing"] > 0]
    if open_rows:
        chart = pd.DataFrame({"gap": [row["missing"] for row in open_rows]}, index=[row["name"] for row in open_rows])
        st.caption("Levels below what the role expects, by skill")
        st.bar_chart(chart, horizontal=True, height=min(420, 40 + 26 * len(open_rows)))

    col_explain, col_plan = st.columns(2)
    with col_explain:
        if st.button("Explain my top gaps", width="stretch"):
            client = need_llm()
            if client:
                with st.spinner("Asking the model to explain, not to re-score..."):
                    try:
                        st.session_state.gap_explain = llm_explain_gaps(client, role, gaps)
                        show_model_note(client)
                    except LLMError as exc:
                        st.error(str(exc))
    with col_plan:
        if st.button("Generate my plan", type="primary", width="stretch"):
            client = need_llm()
            if client:
                with st.spinner("Building the plan frame, then letting the model write the objectives..."):
                    try:
                        skeleton = build_plan_skeleton(gaps, int(profile.get("hours_per_week", 8)), int(profile.get("weeks", 4)), resources)
                        plan = llm_write_plan(client, role, gaps, profile, skeleton, resources)
                        show_model_note(client)
                        state["plan"] = plan
                        state["agent_log"] = state.get("agent_log", [])
                        state["agent_log"].append(
                            {
                                "ts": now_iso(),
                                "action": "plan_created",
                                "reason": f"{len(all_items(plan))} objectives across {len(plan['weeks'])} weeks from {len(open_rows)} open gaps, generated by {plan.get('generated_by','')}.",
                                "item_ids": [item["id"] for item in all_items(plan)],
                            }
                        )
                        save_state(state)
                        st.session_state.state = state
                        st.success("Plan created. Open the Plan screen.")
                        st.rerun()
                    except LLMError as exc:
                        st.error(str(exc))

    explain = st.session_state.get("gap_explain")
    if explain:
        st.divider()
        st.subheader("What this means")
        st.write(explain.get("summary", ""))
        by_id = {row["skill_id"]: row for row in gaps["items"]}
        for row in explain.get("items", []):
            skill = by_id.get(row["skill_id"])
            if not skill:
                continue
            st.markdown(
                f'<div class="card"><h4>{skill["name"]} {pill(skill["bucket"])}</h4>'
                f'<div>{row.get("why_it_matters","")}</div>'
                f'<div class="muted" style="margin-top:8px;"><b>First step:</b> {row.get("first_step","")}</div></div>',
                unsafe_allow_html=True,
            )

    if gaps["extras"]:
        st.divider()
        st.subheader("Transferable skills you already have")
        st.write(", ".join(f'{row["name"]} ({row["level"]}/5)' for row in gaps["extras"]))


# ---------------------------------------------------------------------------
# Screen 3: Plan
# ---------------------------------------------------------------------------

def screen_plan(state: dict, llm: LLMClient | None, roles: dict, resources: list[dict]) -> None:
    plan = state.get("plan")
    if not plan:
        hero("Weekly plan", "No plan yet. Go to Gaps and press 'Generate my plan'.")
        return
    stats = plan_stats(state)
    hero(
        f"Week {stats['week']} of {stats['weeks_total']}",
        f"{stats['done_items']} of {stats['total_items']} objectives done. {stats['this_week_done']} of {stats['this_week_items']} this week. Revision {plan.get('revision', 1)}.",
    )
    st.progress(stats["percent"] / 100 if stats["percent"] else 0.0)

    bar = st.columns([1, 1, 2])
    with bar[0]:
        if st.button("Run agent check", width="stretch"):
            client = get_llm()
            with st.spinner("Reading state and deciding what to change..."):
                result = agent_tick(state, client)
            show_model_note(client)
            st.session_state.state = state
            if result["actions"]:
                st.success(result["summary"])
            else:
                st.info(result["summary"])
            st.rerun()
    with bar[1]:
        with st.expander("What did the agent do?"):
            log = state.get("agent_log", [])[-8:]
            if not log:
                st.caption("Nothing yet.")
            for entry in reversed(log):
                st.markdown(f"**{entry['action']}** - {entry['ts'][:16].replace('T',' ')}  \n{entry['reason']}")

    if stats["stuck_items"]:
        st.warning(f"{stats['stuck_items']} objective(s) marked stuck. Press 'Re-plan this' on them, or run an agent check.")

    for week in plan["weeks"]:
        is_current = week["week"] == stats["week"]
        week_hours = sum(item_hours(item) for item in week["items"])
        label = f"{'▶ ' if is_current else ''}Week {week['week']} - {week.get('theme','')} ({week_hours}h)"
        with st.expander(label, expanded=is_current):
            if not week["items"]:
                st.caption("Nothing scheduled here. Use it to catch up or go deeper on a project.")
            for item in week["items"]:
                render_plan_item(state, item, llm, resources)


def render_plan_item(state: dict, item: dict, llm: LLMClient | None, resources: list[dict]) -> None:
    status = item.get("status", "todo")
    badge = {
        "done": "done",
        "stuck": "stuck",
        "deferred": "deferred",
        "rolled": "moved",
        "replanned": "re-planned",
        "todo": "todo",
    }.get(status, status)
    objective_class = "obj-done" if status == "done" else ""
    st.markdown(
        f'<div class="card"><h4><span class="{objective_class}">{item["objective"]}</span></h4>'
        f'<div class="muted">{item["skill"]} · {item_hours(item)}h · {badge}'
        f'{" · moved from week " + str(item["rolled_from"]) if item.get("rolled_from") else ""}'
        f'{" · from " + item["replanned_from"] if item.get("replanned_from") else ""}</div></div>',
        unsafe_allow_html=True,
    )
    if item.get("tasks"):
        for task in item["tasks"]:
            st.markdown(f"- {task}")
    if item.get("project"):
        st.caption(f"Showable artefact: {item['project']}")
    for rid in item.get("resource_ids", []):
        res = resource_by_id(resources, rid)
        if res:
            st.markdown(f"📚 [{res['title']}]({res['url']}) · {res['provider']} · ~{res['minutes']} min")
    if item.get("replan_note"):
        st.caption(f"Re-plan diagnosis: {item['replan_note']}")
    if item.get("deferred_reason"):
        st.caption(f"Deferred because: {item['deferred_reason']}")

    if status in {"todo", "stuck"}:
        cols = st.columns([1, 1, 3])
        with cols[0]:
            if st.button("Mark done", key=f"done-{item['id']}", width="stretch"):
                item["status"] = "done"
                item["completed_at"] = now_iso()
                state.setdefault("activity", []).append(
                    {"ts": now_iso(), "item_id": item["id"], "skill_id": item["skill_id"], "minutes": item_hours(item) * 60, "note": f"Completed: {item['objective'][:120]}"}
                )
                state.setdefault("agent_log", []).append(
                    {"ts": now_iso(), "action": "objective_done", "reason": f"Completed '{item['objective'][:90]}'.", "item_ids": [item["id"]]}
                )
                save_state(state)
                st.session_state.state = state
                st.rerun()
        with cols[1]:
            with st.popover("I'm stuck", width="stretch"):
                reason = st.text_area(
                    "What is blocking you?",
                    key=f"stucktext-{item['id']}",
                    placeholder="e.g. the docs assume I know decorators; I do not know where to start",
                    height=90,
                )
                if st.button("Re-plan this objective", key=f"stuckbtn-{item['id']}", type="primary"):
                    item["status"] = "stuck"
                    item["stuck_reason"] = reason.strip() or "no reason given"
                    save_state(state)
                    client = get_llm()
                    with st.spinner("Breaking it into smaller steps..."):
                        result = agent_tick(state, client)
                    show_model_note(client)
                    st.session_state.state = state
                    if any(action["action"] == "replan_stuck" for action in result["actions"]):
                        st.success("Re-planned into smaller steps. Scroll up to see them.")
                    else:
                        failed = [a for a in result["actions"] if a["action"] in {"replan_failed", "needs_model"}]
                        st.error(failed[0]["reason"] if failed else "Nothing changed.")
                    st.rerun()
    st.divider()


# ---------------------------------------------------------------------------
# Screen 4: Progress
# ---------------------------------------------------------------------------

def screen_progress(state: dict, llm: LLMClient | None, roles: dict, resources: list[dict]) -> None:
    plan = state.get("plan")
    if not plan:
        hero("Progress", "No plan yet, so there is nothing to track. Generate a plan on the Gaps screen.")
        return
    stats = plan_stats(state)
    hero("Progress", "What actually happened, logged by you, plus the report the agent writes from it.")

    cols = st.columns(4)
    cols[0].metric("Objectives done", f"{stats['done_items']}/{stats['total_items']}")
    cols[1].metric("Hours logged", f"{stats['logged_minutes']//60}h {stats['logged_minutes']%60}m")
    cols[2].metric("Streak", f"{stats['streak_days']} day(s)")
    cols[3].metric("This week", f"{stats['this_week_done']}/{stats['this_week_items']}")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Log what you did")
        items = [item for item in all_items(plan) if item.get("status") in {"todo", "stuck"}]
        labels = {f"{item['skill']} - {item['objective'][:60]}": item["id"] for item in items}
        with st.form("log-activity", clear_on_submit=True):
            picked = st.selectbox("Objective", ["(general study, not tied to one objective)"] + list(labels))
            minutes = st.number_input("Minutes", min_value=5, max_value=600, value=45, step=5)
            note = st.text_input("What did you do?", placeholder="Finished the SQLBolt joins section and wrote 3 practice queries")
            if st.form_submit_button("Log it", type="primary"):
                item_id = labels.get(picked, "")
                skill_id = next((item["skill_id"] for item in items if item["id"] == item_id), "")
                state.setdefault("activity", []).append(
                    {"ts": now_iso(), "item_id": item_id, "skill_id": skill_id, "minutes": int(minutes), "note": note.strip()[:300]}
                )
                save_state(state)
                st.session_state.state = state
                st.success("Logged.")
                st.rerun()

        st.subheader("Per-skill progress")
        for skill, row in sorted(stats["per_skill"].items(), key=lambda kv: (kv[1]["done"] / max(kv[1]["total"], 1))):
            st.progress(row["done"] / max(row["total"], 1), text=f"{skill}: {row['done']}/{row['total']} objectives")

    with right:
        st.subheader("Progress report")
        st.caption("Numbers come from the stored state. The model writes the words.")
        if st.button("Generate progress report", type="primary", width="stretch"):
            client = need_llm()
            if client:
                with st.spinner("Writing the report from your stored activity..."):
                    report = build_report(state, client)
                    show_model_note(client)
                state["report"] = report
                save_state(state)
                st.session_state.state = state
                st.rerun()
        report = state.get("report")
        if report:
            narrative = report.get("narrative") or {}
            if narrative.get("error"):
                st.warning(narrative["error"])
            else:
                st.markdown(f"**{narrative.get('headline','')}**")
                if narrative.get("wins"):
                    st.markdown("What went well")
                    for line in narrative["wins"]:
                        st.markdown(f"- {line}")
                if narrative.get("watch_outs"):
                    st.markdown("Watch out")
                    for line in narrative["watch_outs"]:
                        st.markdown(f"- {line}")
                if narrative.get("next_week"):
                    st.markdown("Next week")
                    for line in narrative["next_week"]:
                        st.markdown(f"- {line}")
            st.download_button(
                "Download report (.md)",
                data=report["markdown"].encode("utf-8"),
                file_name=f"progress-{state['learner']['slug']}-{today_iso()}.md",
                mime="text/markdown",
                width="stretch",
            )

    st.divider()
    st.subheader("Activity log")
    activity = state.get("activity", [])
    if activity:
        table = pd.DataFrame(
            [{"when": entry["ts"][:16].replace("T", " "), "minutes": entry.get("minutes", 0), "skill": entry.get("skill_id", ""), "note": entry.get("note", "")} for entry in reversed(activity[-25:])]
        )
        st.dataframe(table, width="stretch", hide_index=True)
    else:
        st.caption("Nothing logged yet. One line a day is enough for the streak and the report.")

    st.subheader("Agent decisions")
    log = state.get("agent_log", [])
    if log:
        st.dataframe(
            pd.DataFrame([{"when": entry["ts"][:16].replace("T", " "), "action": entry["action"], "why": entry["reason"]} for entry in reversed(log[-20:])]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("The agent has not had to change anything yet.")


# ---------------------------------------------------------------------------
# App shell
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="SkillGap Coach",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    try:
        roles = load_roles()
    except RuntimeError as exc:
        st.error(str(exc))
        return
    resources = load_resources()

    if "state" not in st.session_state:
        learners = list_learners()
        st.session_state.state = load_state(learners[0]) if learners else None

    state, llm = sidebar()

    if state is None:
        hero(
            "SkillGap Coach",
            "An agent that keeps a learning plan honest: it reads your stored progress, re-plans what you are stuck on, and rolls the plan forward.",
        )
        st.markdown("#### Start here")
        name = st.text_input("Your name", placeholder="Aman")
        if st.button("Create my profile", type="primary"):
            if name.strip():
                state = new_state(name)
                save_state(state)
                st.session_state.state = state
                st.rerun()
            else:
                st.warning("Add a name first.")
        st.caption("Everything is stored locally in data/<your-name>.json. No account, no database, no server.")
        return

    if st.session_state.get("model_note"):
        st.caption(st.session_state["model_note"])

    tabs = st.tabs(["1 · Profile", "2 · Gaps", "3 · Plan", "4 · Progress"])
    with tabs[0]:
        screen_profile(state, llm, roles, resources)
    with tabs[1]:
        screen_gaps(state, llm, roles, resources)
    with tabs[2]:
        screen_plan(state, llm, roles, resources)
    with tabs[3]:
        screen_progress(state, llm, roles, resources)

    with st.expander("How the agent loop works (for judges and for you)"):
        st.markdown(
            """
The app is not one chat prompt. It keeps state in `data/<learner>.json` and runs a loop over it.

1. **Profile** stores skills as numbers (0-5) next to a hand-written role file (`roles.json`).
2. **Gap analysis** is plain set arithmetic on those two files: missing = required level - your level,
   priority = importance weight x missing level. A model cannot invent a skill here.
3. **Plan** is built in two steps: a deterministic frame decides which gap gets which week and how many hours
   (that is why it always fits your hours per week), then the model writes objectives, tasks, project ideas and
   picks resources from `resources.json` only.
4. **Agent check** reads the stored plan and acts:
   - a `stuck` objective is sent back to the model, split into 2-3 smaller steps, and the original is marked re-planned;
   - `todo` items left in a past week are rolled into the current week;
   - if completed hours fall below 60% of planned hours, the lowest-priority item is deferred, not silently dropped;
   - three silent days produce a nudge with the single smallest next action;
   - every action is appended to `agent_log` with its reason, which is what you see under "Agent decisions".
5. **Progress report** is written from that stored state, so the numbers in the report and the numbers on screen
   come from the same place.
            """
        )


if __name__ == "__main__":
    main()
