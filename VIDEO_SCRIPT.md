# 3-minute demo video - script and shot list

Total 3:00. Speak about 140 words a minute, so the whole thing is roughly 400 spoken words.
Record in one take with OBS or Windows Game Bar (Win+G). No editing needed, no music.

Before you hit record:
- `.env` has your key, the app runs, and you are logged in as your own learner (not `demo`).
- Your profile is filled and you already have a plan (press **Generate my plan** on the Gaps screen).
- Have one objective marked **done** and one marked **stuck** so the agent has something to react to.
- Zoom the browser to 110% so text is readable on a phone screen.
- Close other tabs, hide notifications, turn off the mic alert sounds.

---

## 0:00 - 0:10 | Hook (10s)

**Screen:** app open on the Plan screen, cursor still.

> "Every student gets the same advice: learn AI. Almost nobody can tell you what *you* are missing,
> in what order, and what to do on Monday. I built an agent that does that."

## 0:10 - 0:30 | The problem (20s)

**Screen:** Profile screen, slowly scroll the skill sliders.

> "I'm a second-year student. I know some Python. When I look at an AI engineer job description I see
> twenty skills and no idea which ones matter for me. Roadmaps online are generic. ChatGPT gives me a
> different answer every time and forgets it tomorrow. So the gap is not information. The gap is a
> plan that survives contact with a real week."

## 0:30 - 1:00 | Demo part 1: Profile and Gaps (30s)

**Screen:** Profile. Point at the role dropdown, the sliders, then press nothing - just scroll.
Then switch to Gaps tab.

> "Here is my profile: target role, hours per week, and an honest self-rating from zero to five for
> each skill. I paste my resume and the model maps it onto a fixed skill list - it can't invent skills.
> The Gaps screen compares me to the role file. Readiness: eighteen percent. Seven critical gaps.
> These numbers come from arithmetic on a JSON file, not from the model, so they don't change when
> the model has a bad day."

## 1:00 - 1:30 | Demo part 2: the plan (30s)

**Screen:** Plan screen, week 1 expanded. Point at objective, three tasks, project, resource links.

> "The plan is built in two steps. Code decides which gap gets which week and how many hours, so it
> fits my ten hours a week. The model writes the objective, three tasks that fit those hours, a small
> project, and it can only recommend links from a file I control. Every item is something I can finish
> and tick off."

## 1:30 - 1:55 | Demo part 3: the agent reacting (25s)

**Screen:** press **I'm stuck** on an objective, type a reason, press **Re-plan this objective**.
Then open "What did the agent do?" and show the log entry.

> "Now the part that makes it an agent. I'm stuck on this one - the docs assume I know async Python.
> I say so. The agent reads my state, sends just that objective back, gets three smaller steps that
> start in the next thirty minutes, marks the original as re-planned, and logs why. It also rolls
> unfinished work into the current week and, if I fall behind, it defers my lowest-priority item
> instead of pretending I'll do four things tonight."

## 1:55 - 2:25 | Progress and report (30s)

**Screen:** Progress tab. Show metrics, per-skill bars, then press **Generate progress report** and
scroll the report. Click the download button once (shows the file name) but you can cancel.

> "Everything I finish is logged. Streak, hours, per-skill progress. The report is written from the
> same stored state, so the numbers on screen and the numbers in the report can't disagree. I can
> download it as markdown and send it to a mentor."

## 2:25 - 2:50 | How it is built (25s)

**Screen:** switch to the "How the agent loop works" expander at the bottom, or show `data/demo.json`
in an editor for five seconds.

> "Under the hood: one Streamlit app, a JSON file per learner, no database and no vector store. Gemini
> with structured JSON output, called five ways: extract skills, explain gaps, write the plan, re-plan
> a stuck objective, write the report. The state file is the memory. The loop reads it, decides, writes
> it back, and keeps a reason for every change."

## 2:50 - 3:00 | What's next (10s)

> "Next I'd add a real resource check so dead links get replaced automatically, and let two people
> share one plan, because study partners keep each other honest. It's live, the code is on GitHub,
> and I'm using it on myself this week."

---

## If something fails on camera

- **API error:** switch to the `demo` learner in the sidebar and say "this is the sample learner, same
  app". Never fake a model call.
- **Model is slow:** keep talking about the gap maths while it spins. The spinner is fine on camera.
- **Wrong screen:** do not restart the take. Say "let me show you the plan" and click.

## Checklist after recording

- [ ] Exactly 3:00 or a few seconds under. Judges watch many of these.
- [ ] Audio clear, no fan noise, no notification sounds.
- [ ] Your face is not needed. Screen plus voice is enough.
- [ ] Upload unlisted to YouTube, or attach the file if the form allows it. Test the link in a private
      window before you submit it.
