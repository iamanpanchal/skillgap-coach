# SkillGap Coach - handoff

Everything for the Agentic AI Hackathon '27 submission is in this folder. Nothing has been posted,
submitted or uploaded anywhere.

## What is inside

| File | What it is |
| --- | --- |
| `app.py` | The working Streamlit app, ~1,750 lines, one file. Four screens: Profile, Gaps, Plan, Progress. |
| `roles.json` | Six roles (AI engineer, ML engineer, data analyst, backend, frontend, product manager) with required skills, expected level 1-5, importance weight and a one-line reason. Hand-written, so the model cannot invent a role or a skill. |
| `resources.json` | 46 free resources, tagged by skill, every URL checked on 1 Jan 2027. The model may only pick from this list. |
| `data/demo.json` | A sample learner ("demo") with a filled profile, plan and some progress, so the app has something to show immediately. Delete it to start clean. |
| `requirements.txt` | streamlit, google-genai, pandas, pypdf. |
| `.env.example` | Copy to `.env`, paste your Gemini key. |
| `tests/test_logic.py` | 18 tests for everything that is not the model. All pass. |
| `README.md` | Setup for a Windows beginner, copy-paste, plus troubleshooting and optional free deployment. |
| `VIDEO_SCRIPT.md` | Timed 3-minute script with a shot list, what to have on screen before recording, and what to say if the API fails on camera. |
| `LINKEDIN_POSTS.md` | Three posts (1, 2, 3 Jan) in first person, each tagging Product Space, plus an engagement checklist. |
| `screenshots/` | Six screenshots of the running app (taken in offline demo mode, see caveat below). |

## Setup, in order

1. Install Python 3.10+ from python.org and tick **"Add python.exe to PATH"**.
2. Open PowerShell in this folder.
3. `python -m venv .venv` then `.venv\Scripts\activate`
4. `pip install -r requirements.txt`
5. `copy .env.example .env`, then `notepad .env` and paste your key after `GEMINI_API_KEY=`.
6. `streamlit run app.py` - browser opens at http://localhost:8501.
7. In the app: create your own profile (sidebar: **+ New learner**), rate your skills, paste your
   resume, **Save profile** -> **Gaps** -> **Generate my plan** -> **Plan** -> mark something done,
   press **I'm stuck** on something else -> **Progress** -> **Generate progress report**.

`README.md` has the same steps with screenshots-level detail and a troubleshooting table.

## What only you can do

1. **Get a free Gemini key** at https://aistudio.google.com/apikey and put it in `.env`. The app runs
   without one for profile and gap analysis, but the plan, re-plan and report need it.
2. **Run it once yourself before recording.** Change something in `roles.json` or `resources.json` so
   it is partly yours.
3. **Record the 3-minute video** using `VIDEO_SCRIPT.md`. Unlisted YouTube link, test it in a private
   window.
4. **Post the three LinkedIn posts** on 1, 2 and 3 January, tagging Product Space, and reply to
   comments. Take the likes-and-comments screenshot on 3 Jan before 11:30 PM IST - the bonus points
   come from that screenshot.
5. **Submit** through the Google Form from the official WhatsApp channel: title, description, GitHub
   repo link, demo video link, LinkedIn post link, engagement screenshot.
6. **Push to GitHub** if you want a repo link (keep `.env` out - `.gitignore` already covers it).

## Honest caveats

- **The app has not been run against the live Gemini API.** I had no key. Everything that does not
  need the model is tested (18 tests, all passing) and the app has been run and clicked through in
  offline demo mode. The model calls are wired through the official `google-genai` SDK and the request
  shape was verified against Google's endpoint with a deliberately invalid key: it reached Google and
  came back with "API key not valid", which means the SDK call, model id and JSON mode config are
  accepted. The first real call is yours to make.
- **Model names move.** The default is `gemini-flash-latest` (a rolling alias), with automatic
  fallbacks to `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite` and `gemini-2.5-flash`.
  If all fail you get a clear error naming the ids and telling you to set `GEMINI_MODEL` in `.env`.
- **The screenshots were taken in offline demo mode** (`LEARNER_AGENT_OFFLINE=1`), so the sidebar shows
  an OFFLINE DEMO MODE banner and the report text is a canned fixture. With your key the same screens
  show real model output. Do not use these screenshots as proof of model output in the video; record
  your own run instead.
- **Free-tier prompts can be used by Google to improve their products.** Do not paste anything private
  into the resume box.
- **Six roles only, by design.** The role list is a hand-written file so the model cannot hallucinate a
  job market. Adding a role is a JSON edit, no code change.
- The plan's hour allocation is deterministic (priority-weighted), so a learner with 2 hours a week and
  eight gaps gets a thin plan rather than an impossible one. That is intentional, not a bug.

## Where the 25% LinkedIn score is won

The three posts in `LINKEDIN_POSTS.md` are written to be specific and self-critical, because judges
read a lot of hype. The engagement bonus is a screenshot race, so post early in the evening and reply
to every comment. Commenting on other participants' posts is the cheapest way to get comments back.
