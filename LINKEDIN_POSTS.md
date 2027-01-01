# Three LinkedIn posts - 1, 2, 3 January

The hackathon scores LinkedIn content and engagement at 25%, plus up to +10 bonus for engagement.
That rewards one thing: posting every day, early, and replying to comments. Do not post all three at once.

Rules for all three:
- Tag **Product Space** with `@` and pick the page from the dropdown (typing the name without picking
  it does not create a tag).
- Hashtags at the end: `#AgenticAIHackathon #ProductSpace #BuildInPublic #AIEngineering`
- Post between 6 and 9 PM IST. Reply to every comment within an hour, with a real sentence, not "thanks".
- Attach one screenshot per post (use the ones in `screenshots/` or take your own - your own is better).
- Before posting, run the app once and make sure the line you are claiming is actually true.

---

## Post 1 - 1 January (after the kickoff)

> Today I joined the Agentic AI Hackathon by Product Space. The problem statement: build an AI agent
> for learning and skill gaps.
>
> I picked it for a selfish reason. I'm in semester 4, I know some Python, and every AI engineer job
> description I read looks like a wall of twenty skills. I never know which one to pick up first, or
> what to do on a Monday night after college.
>
> So I'm building SkillGap Coach. You put in your target role, rate your skills honestly, paste your
> resume. It finds the gaps, turns them into a weekly plan with free resources and a small project,
> and tracks what you actually finish.
>
> Day 1 progress: profile screen, skill-gap maths and the gap table working. The numbers come from a
> role file I wrote by hand, not from the model, because I don't want it inventing skills I need.
>
> Two days left. I'll post what breaks tomorrow.
>
> If you're learning to code right now: what's the one skill you keep postponing? I want to know what
> people actually avoid.

*Why this works:* concrete, one honest limitation (it's day 1, half-built), ends with a question that
people can answer in one line. That question is what gets comments.

---

## Post 2 - 2 January (the agent loop)

> Day 2 of the Agentic AI Hackathon by Product Space.
>
> Yesterday my app was a form and a table. Today it became an agent, and the difference was not a
> better prompt.
>
> My first version was one big prompt: "here is my profile, make me a plan". It gave me a different
> answer every time, and it never knew what I had actually done. Useless by Wednesday.
>
> So I moved the memory out of the prompt and into a JSON file: every objective, its status, hours,
> what I logged. The agent now runs a loop over that file:
>
> - objective marked stuck -> the model breaks just that one into 2-3 steps that start tonight, and
>   the original is marked re-planned
> - unfinished work from last week -> rolled into this week
> - behind on hours -> the lowest-priority item gets deferred, with the reason written down
> - three silent days -> one nudge with the smallest next action
>
> Every decision is logged with its reason, so I can see why the plan changed instead of wondering
> why week 2 looks different.
>
> What broke today: the model kept returning resources I never gave it. Fixed by making it choose
> only from a resource file I control.
>
> Recording the 3-minute demo tomorrow. Still need to make the progress report less boring.

*Why this works:* it shows engineering judgement, names a real failure, and does not pretend the app
is finished. Judges read a lot of "excited to share" posts; this one has a decision in it.

---

## Post 3 - 3 January (submission day)

> Submitted. Agentic AI Hackathon by Product Space, 3 days, one app.
>
> SkillGap Coach is an agent that keeps a learning plan honest. You give it a target role, your honest
> skill levels and your resume. It finds the gaps, writes a weekly plan that fits your hours, and when
> you get stuck it re-plans that objective instead of leaving you with a plan you're avoiding.
>
> What it does: four screens (profile, gaps, plan, progress), Gemini with structured JSON output,
> state in a JSON file per learner, agent decisions logged with reasons.
>
> What it does not do: no login, no database, no live job-market data. The role list is six roles I
> wrote by hand, so it can't invent a role that doesn't exist. The plan is only as good as the honesty
> of your self-rating.
>
> What I'd build next: check resource links automatically, and let two people share one plan so study
> partners keep each other accountable.
>
> Three days ago I had never shipped an agent loop. The thing I'll keep: state beats prompting. A
> prompt forgets you. A file remembers.
>
> Demo: [link] - code: [GitHub link]
>
> Thanks to Product Space for the push. If you're a student stuck on where to start with AI, ask me
> anything in the comments, I'll answer all of them tonight.

*Why this works:* the "what it does not do" section is the honest part that makes the rest believable,
and "ask me anything" gives people a reason to comment before the deadline screenshot.

---

## Engagement checklist for the 3 days

- [ ] Comment on 5 other participants' posts each day. Real comments, not "great work".
- [ ] Reply to every comment on your own posts, and ask a follow-up question in the reply. Threads
      count as engagement.
- [ ] Post a story reshare of your own post on day 2 and 3 (keeps it in front of people).
- [ ] Take the likes-and-comments screenshot on 3 January **before 11:30 PM IST** and submit it with
      the form. The bonus is decided from that screenshot, so do not leave it to the last minute.
- [ ] If the form asks for the LinkedIn post link, use the day-3 post link, not your profile.
