"""Non-LLM logic tests. Run:  python -m unittest discover -s tests -v"""

import os
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

os.environ["LEARNER_AGENT_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app  # noqa: E402


def make_state(skills=None, role_id="ai-engineer", hours=8, weeks=4, start=None):
    roles = app.load_roles()
    role = app.role_by_id(roles, role_id)
    state = app.new_state("Test Learner")
    state["profile"].update({"role_id": role_id, "hours_per_week": hours, "weeks": weeks, "goal": "get an AI internship"})
    state["skills"] = skills or {"python": {"name": "Python", "level": 3, "source": "self"}}
    state["gaps"] = app.compute_gaps(role, state["skills"])
    resources = app.load_resources()
    skeleton = app.build_plan_skeleton(state["gaps"], hours, weeks, resources, start=start)
    llm = app.LLMClient(api_key="offline", model="offline")
    state["plan"] = app.llm_write_plan(llm, role, state["gaps"], state["profile"], skeleton, resources)
    return state, role, resources


class TestGapMath(unittest.TestCase):
    def test_missing_levels_and_buckets(self):
        roles = app.load_roles()
        role = app.role_by_id(roles, "ai-engineer")
        skills = {
            "python": {"name": "Python", "level": 4, "source": "self"},   # need 4 -> covered
            "git-github": {"name": "Git & GitHub", "level": 1, "source": "self"},  # need 3 -> 2 short, weight 4 -> critical
            "sql": {"name": "SQL", "level": 2, "source": "resume"},        # need 3 -> strengthen
        }
        gaps = app.compute_gaps(role, skills)
        by_id = {row["skill_id"]: row for row in gaps["items"]}
        self.assertEqual(by_id["python"]["missing"], 0)
        self.assertEqual(by_id["python"]["bucket"], "have")
        self.assertEqual(by_id["git-github"]["missing"], 2)
        self.assertEqual(by_id["git-github"]["bucket"], "critical")
        self.assertEqual(by_id["sql"]["bucket"], "strengthen")
        self.assertEqual(by_id["sql"]["source"], "resume")
        self.assertTrue(0 <= gaps["readiness"] <= 100)
        priorities = [row["priority"] for row in gaps["items"]]
        self.assertEqual(priorities, sorted(priorities, reverse=True))

    def test_unknown_skills_are_extras(self):
        roles = app.load_roles()
        role = app.role_by_id(roles, "data-analyst")
        gaps = app.compute_gaps(role, {"c-plus-plus": {"name": "C++", "level": 4}})
        self.assertIn("C++", [row["name"] for row in gaps["extras"]])

    def test_no_skills_means_zero_readiness(self):
        roles = app.load_roles()
        role = app.role_by_id(roles, "backend-developer")
        gaps = app.compute_gaps(role, {})
        self.assertEqual(gaps["readiness"], 0)
        self.assertTrue(all(row["bucket"] != "have" for row in gaps["items"]))

    def test_aliases_map_to_canonical_ids(self):
        self.assertEqual(app.normalise_skill("JS"), "javascript")
        self.assertEqual(app.normalise_skill("PostgreSQL"), "sql")
        self.assertEqual(app.normalise_skill("Power BI"), "power-bi")
        self.assertEqual(app.normalise_skill("something odd!"), "something-odd")


class TestPlanFrame(unittest.TestCase):
    def test_plan_covers_weeks_and_slots(self):
        state, role, resources = make_state()
        plan = state["plan"]
        self.assertEqual(len(plan["weeks"]), 4)
        items = app.all_items(plan)
        self.assertGreater(len(items), 3)
        for item in items:
            self.assertTrue(item["objective"])
            self.assertEqual(len(item["tasks"]), 3)
            self.assertEqual(item["status"], "todo")
            self.assertTrue(set(item["resource_ids"]) <= {res["id"] for res in resources})
            for rid in item["resource_ids"]:
                res = app.resource_by_id(resources, rid)
                self.assertIn(item["skill_id"], res["skills"], "resource must actually cover the skill")

    def test_weekly_hours_are_respected(self):
        state, role, resources = make_state(hours=6, weeks=3)
        for week in state["plan"]["weeks"]:
            self.assertLessEqual(week["hours"], 6 + 2)  # one slot may round up by 2h

    def test_plan_is_reproducible(self):
        start = date(2027, 1, 1)
        a, _, _ = make_state(start=start)
        b, _, _ = make_state(start=start)
        self.assertEqual([i["objective"] for i in app.all_items(a["plan"])],
                         [i["objective"] for i in app.all_items(b["plan"])])


class TestAgentLoop(unittest.TestCase):
    def test_stuck_objective_is_replanned_in_place(self):
        state, role, resources = make_state()
        item = app.all_items(state["plan"])[0]
        item["status"] = "stuck"
        item["stuck_reason"] = "the docs assume I know decorators"
        before = len(app.all_items(state["plan"]))
        with tempfile.TemporaryDirectory() as tmp:
            app.DATA_DIR = Path(tmp)
            result = app.agent_tick(state, app.LLMClient(api_key="offline"), today=date.fromisoformat(state["plan"]["start_date"]))
        actions = [action["action"] for action in result["actions"]]
        self.assertIn("replan_stuck", actions)
        self.assertEqual(item["status"], "replanned")
        self.assertGreater(len(app.all_items(state["plan"])), before)
        steps = [row for row in app.all_items(state["plan"]) if row.get("replanned_from") == item["id"]]
        self.assertTrue(2 <= len(steps) <= 3)
        for step in steps:
            self.assertEqual(step["week"], item["week"])
            self.assertEqual(step["status"], "todo")
        self.assertEqual(state["plan"]["revision"], 2)
        self.assertTrue(any("replan_stuck" == entry["action"] for entry in state["agent_log"]))

    def test_overdue_items_roll_into_current_week(self):
        start = date.today() - timedelta(days=15)
        state, role, resources = make_state(start=start)
        with tempfile.TemporaryDirectory() as tmp:
            app.DATA_DIR = Path(tmp)
            result = app.agent_tick(state, app.LLMClient(api_key="offline"), today=date.today())
        week_now = app.plan_week(state["plan"])
        self.assertIn("roll_forward", [a["action"] for a in result["actions"]])
        for week in state["plan"]["weeks"]:
            if week["week"] < week_now:
                self.assertFalse([i for i in week["items"] if i["status"] == "todo"])
        moved = [i for i in app.all_items(state["plan"]) if i.get("rolled_from")]
        self.assertTrue(moved)
        self.assertTrue(all(i["week"] == week_now for i in moved))

    def test_behind_pace_defers_instead_of_dropping(self):
        start = date.today() - timedelta(days=21)
        state, role, resources = make_state(start=start, hours=10, weeks=4)
        # nothing done, but lots of planned hours in the past
        with tempfile.TemporaryDirectory() as tmp:
            app.DATA_DIR = Path(tmp)
            app.agent_tick(state, app.LLMClient(api_key="offline"), today=date.today())
        deferred = [i for i in app.all_items(state["plan"]) if i["status"] == "deferred"]
        self.assertTrue(deferred)
        self.assertIn("deferred_reason", deferred[0])

    def test_tick_without_plan_is_a_no_op(self):
        state = app.new_state("Empty")
        result = app.agent_tick(state, None)
        self.assertEqual(result["actions"], [])

    def test_stuck_without_model_reports_needs_model(self):
        state, role, resources = make_state()
        app.all_items(state["plan"])[0]["status"] = "stuck"
        with tempfile.TemporaryDirectory() as tmp:
            app.DATA_DIR = Path(tmp)
            result = app.agent_tick(state, None, today=date.fromisoformat(state["plan"]["start_date"]))
        self.assertIn("needs_model", [a["action"] for a in result["actions"]])


class TestStoreAndReport(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            app.DATA_DIR = Path(tmp)
            state = app.new_state("Aman Panchal")
            self.assertEqual(state["learner"]["slug"], "aman-panchal")
            app.save_state(state)
            loaded = app.load_state("aman-panchal")
            self.assertEqual(loaded["learner"]["name"], "Aman Panchal")
            self.assertIn("aman-panchal", app.list_learners())

    def test_report_has_numbers_and_sections(self):
        state, role, resources = make_state()
        first = app.all_items(state["plan"])[0]
        first["status"] = "done"
        state["activity"].append({"ts": app.now_iso(), "item_id": first["id"], "skill_id": first["skill_id"], "minutes": 60, "note": "did it"})
        report = app.build_report(state, app.LLMClient(api_key="offline"))
        self.assertIn("# Progress report", report["markdown"])
        self.assertIn("## What the agent changed and why", report["markdown"])
        self.assertEqual(report["stats"]["done_items"], 1)
        self.assertIn("headline", report["narrative"])
        self.assertNotIn("error", report["narrative"])

    def test_streak_counts_consecutive_days(self):
        today = date.today()
        activity = [
            {"ts": (today).isoformat() + "T10:00:00"},
            {"ts": (today - timedelta(days=1)).isoformat() + "T10:00:00"},
            {"ts": (today - timedelta(days=2)).isoformat() + "T10:00:00"},
            {"ts": (today - timedelta(days=5)).isoformat() + "T10:00:00"},
        ]
        self.assertEqual(app.streak_days(activity), 3)
        self.assertEqual(app.streak_days([]), 0)


class TestModelErrors(unittest.TestCase):
    def test_missing_key_fails_loudly(self):
        client = app.LLMClient(api_key="", model="gemini-flash-latest")
        was_offline, app.OFFLINE = app.OFFLINE, False
        try:
            with self.assertRaises(app.LLMError) as ctx:
                client.call_json("plan", "prompt")
            self.assertIn("GEMINI_API_KEY", str(ctx.exception))
        finally:
            app.OFFLINE = was_offline

    def test_fenced_json_is_parsed(self):
        payload = app.parse_json_response('```json\n{"skills": []}\n```')
        self.assertEqual(payload, {"skills": []})

    def test_garbage_raises(self):
        with self.assertRaises(ValueError):
            app.parse_json_response("sorry, I cannot do that")


if __name__ == "__main__":
    unittest.main()
