# Final Capstone Completion Matrix

| Requirement | Evidence | Status | Limitation |
|---|---|---|---|
| API endpoints and startup | app/main.py, app/schemas.py, tests/api_checks.py | PASS | None |
| ETA/cancellation API equality within 1e-9 | tests/api_checks.py run | PASS | Maximum differences were 0 |
| Docker build and health check | Dockerfile, docs/verification_log.md | NOT VERIFIED | Docker is not installed or available in PATH |
| Release gates | mlops/pipeline_gates.py | PASS | None |
| Deliberate gate failure exit code | docs/verification_log.md | PASS | Temporary constant-column fixture exit code was 1 |
| 200-request logging and percentiles | tests/test_task4_monitoring.py, docs/verification_log.md | PASS | Test log used a temporary path |
| Twenty safe log examples | docs/verification_log.md | PASS | No personal/request-body fields |
| Unshifted drift table | mlops/drift.py, docs/verification_log.md | PASS | None |
| Shifted drift table | mlops/drift.py, docs/verification_log.md | PASS | Shifted distance and weather are significant |
| Five-city fairness | src/responsible_ai.py, reports/partE_responsible_ai.md | PASS | Small positive denominators make city metrics unstable |
| Privacy inventory | src/responsible_ai.py | PASS | 13 data files and 108 fields inventoried |
| ETA and cancellation model cards | docs/model_card_eta.md, docs/model_card_cancel_risk.md | PASS | None |
| Three cancellation oversight bands | docs/partE responsible report; Part B report | PARTIAL | Three probability boundaries, orders/1000 and band cost are unavailable |
| Decision records and risk register | docs/decisions.md | PASS | None |
| Git commit requirement | Git repository status/history | PARTIAL | One meaningful initial commit exists on main; 12 commits across 8 days are not demonstrated |
| README reproducible commands | README.md | PASS | Docker commands are documented but unverified |

## Git result

- Branch: `main`
- Existing commits: 0
- Configured remotes: none
- 12-commit requirement: not satisfied
- 8-calendar-day requirement: not satisfied
- An artificial commit history will not be created.
