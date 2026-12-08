## What and why

## Checklist
- [ ] `pytest` passes
- [ ] Follows the rules in CLAUDE.md / CONTRIBUTING.md (seeded, app never trains, real data only via a `source`, Friend/Foe never presented as ground truth, runs on CPU)
- [ ] No `data/`, `models/` or `results/**/raw/` committed
- [ ] If reported numbers change: `python -m radar.core.run --final` rerun and `results/` committed
- [ ] Decisions or divergences recorded in `docs/decisions.md` (and README if setup changed)
- [ ] HANDOVER.md / CHANGELOG.md updated if status or known issues changed
