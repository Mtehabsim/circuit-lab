# Invite-only hosting: code changes

Status: **approved and built on 28 December 2026**, on the branch `invite-only-hosting`. Not deployed. The attack and load tests must still pass on the real server before anyone is invited.

## What this is for

Let 10 to 20 invited people open a link, sign in, and use CircuitLab, at no hosting cost. They are not close friends, so their code cannot be trusted. This document covers the code. Setting up the server is a separate discussion.

**Goals**

- Learner code cannot reach the server's files, the database, other people's work, the hidden answers, the passwords or the internet.
- Only invited people can sign in. Progress belongs to an account and follows the person between devices.
- One person cannot use up the server.
- Working on a Mac stays as simple as it is now: no sign-in and no Docker.

**Not in this version:** open sign-up, payments, streaks, leaderboards, public profiles, an admin website, new problems, more than one server.

**This has failed if** a learner can read someone else's work or the hidden answers, or if hosting makes local development harder.

## How it works today

- Learner code starts in five places: `runner.py` (`run_code`), `kernel.py`, `foundation_grader.py`, `investigation.py` (`collect`) and `palindrome_research.py` (`replay`). All five start an ordinary process with a full copy of the server's environment.
- A test on 24 December showed learner code could open the database, read the hidden test sets, see a server secret, and had write permission on the grader.
- Grading already runs in a separate process that works out the expected answers itself. That separation is worth keeping.
- The browser invents a random `session_id`, and the server believes whatever it is sent. Every table uses it as the owner of the data.
- Four notebooks can be open at once, across everyone.

## Approaches considered

| Approach | For | Against |
|---|---|---|
| **Oracle's free server (chosen)** | Always on; the app keeps its current shape | Needs a card for the identity check; Oracle can reclaim idle servers |
| Vercel, Supabase and Vercel Sandbox | No card, always on | Largest rewrite; loading PyTorch in the sandbox is untested |
| The user's Mac with Tailscale Funnel | No card | Only works while the Mac is awake |

For the sandbox itself, plain Docker shares the server's kernel with learner code, so one kernel bug could be enough to escape. Docker with gVisor adds a second barrier and supports Oracle's ARM processors. This design uses gVisor.

## The changes

### 1. One way to start learner code

- Add `backend/circuit_api/sandbox.py`. All five places go through it. It has two modes: `local` (an ordinary process, as now) and `docker`.
- Stop copying the server's environment. Each process gets a short, fixed list of settings.
- In hosted mode the server refuses to start unless the sandbox and sign-in are both set up, so it cannot be put online unprotected by mistake.

### 2. The sandbox

- Each notebook, run and graded script gets its own container, using gVisor.
- The container has no network, a read-only file system, a small temporary folder, no special privileges, and limits on memory, processor use, number of processes and output.
- The image is built from a list of allowed files. It leaves out the challenge files with hidden data, the written solutions, the code that works out expected answers, the held-out string lengths and the database. `investigation.py` is included, because the workspace uses its rules to check an experiment's design. It holds no answers.
- Each job receives only its own folder and the models it needs. Models used only for grading are provided only during grading.
- Jobs currently pass file paths from the server. These must be translated to paths inside the container.
- Stopping a run must stop the container too. Stopping only the `docker` command would leave it running. Leftover containers are cleaned up at startup.
- Time limits will be measured on the real server and adjusted, because containers start more slowly.

### 3. Accounts

- Google sign-in, so no passwords are stored. GitHub can be added later.
- Two new tables: `users` and `invites`. An email that is not on the invite list cannot create an account. Removing an invite ends that person's access.
- After sign-in, the server identifies people by a secure cookie. It ignores any `session_id` the browser sends. Requests that change data are protected against being triggered from other sites.
- Existing tables keep the `session_id` column and store the account's ID in it, so they need no rebuild.
- On a Mac, local mode works as now, without signing in.
- The frontend gets a sign-in page, a "not invited" page, the person's name and a sign-out button.
- Commands to add, remove and list invites, and to delete a person's data.

### 4. Fair use

- One open notebook and one running job per person. Opening another problem closes the previous notebook, and the page says so.
- Limits per person: 30 runs and 10 submissions a minute.
- Up to 10 notebooks open across the server, adjustable after a load test. When it is full, people see a clear message asking them to try again shortly.

### 5. Ready to host

- The server delivers the web page itself, so there is one address.
- The database uses write-ahead logging, so reading and saving do not block each other, and gets a backup command.
- Messages such as "check the local API" are reworded for hosted use.
- The sign-in page says what is stored: name, email, code and progress.

## Order of work

Each stage ends with the full test suite passing.

1. One way to start learner code, and the clean environment. Nothing visible changes.
2. The sandbox.
3. Accounts and invites.
4. Fair-use limits.
5. Hosting changes.
6. Full check: two accounts in a real browser, plus the attack tests below.

## How we will know it works

- **Attack tests, run from inside a learner's script:** open the database, read hidden answers, read server secrets, change the grader, use the internet, start endless processes, use too much memory, and keep running after being stopped. Every one must fail.
- **Accounts:** someone without an invite is refused; signed-out requests are refused; one person cannot read or change another's runs, drafts or reports by any address.
- **Existing behaviour:** the current tests and browser journeys still pass in local mode, and every problem gives the same grade in the sandbox as outside it.
- **Load:** 10 people working at once on the real server.

Plain Docker can be tested on a Mac once Docker is installed. The gVisor barrier and the load test need the real server, so **no invitations go out until those pass there.**

## Known limits

- A determined person could still fake their *own* score, because some results are reported by the process running their code. It would not expose anyone else. This would need fixing before scores mean anything publicly.
- The API needs permission to start containers, which is close to full control of the server. Learner code never gets it. Before a public launch, this should move to a small separate service.
- The original product plan asked for a separate API service, isolated workers and a trusted grading service. Here they are separate processes on one server, not separate machines.
- Notebooks live in the memory of one API process, so this design does not spread over several servers.

## Choices made here, open to change

Google rather than GitHub; one notebook per person; 10 notebooks in total; 30 runs and 10 submissions a minute; streaks left out until the pilot.

## Decisions made while building

- **Learner results are never unpickled.** Experiment tensors used to come back as a PyTorch file, which can attack the program that opens it. They now come back as plain JSON.
- **Containers are loaded in advance.** Loading PyTorch and TransformerLens takes several seconds, so a few containers wait ready. Each serves one person, then is destroyed. Files are sent in, so no part of the server's disk is attached.
- **One person's runs on a problem share a container.** Each fresh run is a clean copy of a process that has never run their code. A submission always gets a container of its own.
- **Learner output is filtered.** Only known fields with the expected types are kept, so a script cannot make its result look like a grade.
- **The startup check starts a real container.** It refuses to go on if that container has network access, a writable image, root, or the server's own kernel, which would mean gVisor is missing.
- **Containers stop themselves.** Each has its own time limit, in case the server dies before stopping it.
- **Extra limits:** four runs and two submissions at once across the server, with others waiting up to 90 seconds; 1,500 runs and 300 submissions a day per person; output kept for each person's latest 300 runs and all submitted ones. Code is always kept.
- **A full server never closes a notebook used in the last five minutes.**
- **Newer work from another device wins** when a page opens. The browser's copy stays available through Undo.
- **The Jupyter export is hidden when hosted**, because it needs a local copy of CircuitLab.
- **Bookmarks and opened hints stay in the browser.** Moving them to the account can wait for the pilot.
