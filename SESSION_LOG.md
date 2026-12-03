# Session log
<!-- last_commit: 8af339b764705281952950d6a96231da056bac48 -->

Append-only. One entry per work session, newest at the bottom. This exists
because work on this project happens across different machines, IDEs, and
tool sessions that don't share memory with each other -- this file is the
one thing that does.

**Mode: solo.** Just your own running notes -- first person, informal is fine.

---
## 2026-11-16

<!-- TODO: what happened, what was decided, what's unresolved/next. -->

Commits since last entry:
```
8af339b 2026-09-17 Run the test suite in CI
9fc945b 2026-08-27 Remove a scratch debugging script that should not have been committed
0df674b 2026-08-27 Experiment tracker: durable metric logging on SQLite with early failure detection
```

---

## 2026-12-02

Engineering loop run by Claude (standard depth: baseline tests, UI and backend start check, ruff bug-class lint, passive secrets scan).

- Tests: **PASS** `pytest` - 21 passed, 1 warning in 6.81s
- UI/backend: PASS: starts through the launcher and renders (ZERO spec)
- Changed: 
  - UI: styled form controls and the Run button, fixed the `el()` helper
- Nothing committed. Report: `C:\Projects\engineering\projects\experiment-tracking-dashboard.md`

---

## 2026-12-03 (Phase D remediation)

Fix by Claude, approved by the user.

- Defect (Low) fixed: Non-integer runs/steps/seed -> 400 instead of a dropped connection.
- Files: `ui.py` (+9 / -3). Patch: `engineering/evidence/phaseD/remediation/`.
- Regression test `test_ui_input_validation.py`: fails on the old code (http.client.RemoteDisconnected), passes on the fix.
- Suite `python -m pytest -q`: 21 passed -> 22 passed; test_tracker.py 21/21. Phase D: FAIL (3/4 scenarios) -> PASS (4/4 scenarios).
- Earlier uncommitted work preserved. Nothing committed.
- Report: `C:\Projects\engineering\PHASE_D_REMEDIATION.md`

---
