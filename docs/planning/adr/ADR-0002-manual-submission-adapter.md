# ADR-0002 — Manual fill-sheet submission now; automation adapter later

**Status:** Proposed

**Context:** Scorito has no CSV/bulk import and no public entry API (research §5); submission is web/app
only. The user chose "decide later" on automation. The deadline is tight.

**Decision:** WP6 emits an ordered, human-readable **fill-sheet** (72 scores in entry order + 6 topscorers
+ champion) plus a readback/checksum in the sanity panel. Define a `SubmissionAdapter` Protocol; ship a
`ManualFillSheetAdapter`. A `PlaywrightSubmitAdapter` is an optional later layer behind the same Protocol.

**Consequences:** Zero ToS/scraping risk and fastest to ship; the human types the entry (mitigated by an
ordered sheet + checksum). Automation can bolt on without touching the optimizer.

**Alternatives:** Build Playwright auto-submit now (fragile, login-dependent, ToS risk, slower to ship).
