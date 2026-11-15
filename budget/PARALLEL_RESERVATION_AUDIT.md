# Audit: E2 parallel reservation attempt (session B), 2026-11-14

**Question (user, 2026-11-15):** did the failed parallel reservation attempt create any overlapping active or billable session?
**Answer:** no.
- Neither session-B record ever reached a running state.
- Both cost $0.
- At most two of our records were open at the same time, which is within the course cap of 2.
- The E2 session (C) was requested only after the E1R session's `ended_at` had been recorded.

Experimental results are unaffected; nothing here changes them.

**Sources:**
- broker records (`ece661 --json compute list`, read 2026-11-15);
- orchestrator logs: `results/batch_e2/session/local_orchestrator.log` for session C; the session-B log is reproduced below;
- `budget/ledger.csv`.

## 1. Broker records
| Id | Purpose | Zone | Requested (UTC) | State | running_hours | est_cost_usd | ended_at (UTC) |
|---|---|---|---|---|---|---|---|
| 04fe17d519f3eb3f | batch-e1-resume (E1R) | europe-west4-a | 14 Nov 15:00:00 | ended | 5.90 | 7.965 | 14 Nov 20:57:50 |
| 317a97293b5e57f7 | batch-e2-ts (B) | europe-west4-a | 14 Nov 19:20:48 | **failed** (ZONE_RESOURCE_POOL_EXHAUSTED) | **0.00** | **0.00** | 14 Nov 19:31:50 |
| af4254f3dbd80a00 | batch-e2-ts (B fallback) | southamerica-west1-a | 14 Nov 19:32:00 | **failed** (ZONE_RESOURCE_POOL_EXHAUSTED) | **0.00** | **0.00** | 14 Nov 19:42:50 |
| 75184983d79294d3 | batch-e2 (C) | europe-west4-a | 14 Nov 20:58:20 | ended | 6.08 | 8.2125 | 15 Nov 03:06:50 |

No record is non-terminal now.

## 2. Overlap timeline
```
15:00 ──────────────── E1R running (5.90 h) ──────────────── 20:57:50 ended
        19:20:48 B1 pending → failed 19:31:50 (never running)
                    19:32:00 B2 pending → failed 19:42:50 (never running)
                                                               20:58:20 C requested → 03:06:50 ended
```
- **During session B:** at most 2 records were open at once (E1R plus one pending B request). The B orchestrator ran with `MAX_OPEN=2` and logged "OPEN (other purpose, allowed by MAX_OPEN=2): 04fe17d5" before each request.
- **B1 and B2 never overlapped:** B2 was requested 10 s after B1's `ended_at` (19:31:50 → 19:32:00).
- **C did not overlap E1R:** C was requested 30 s after E1R's `ended_at` (20:57:50 → 20:58:20), after the orchestrator had confirmed it.
- **No retry loop:** one request per zone, then "NO CAPACITY … stopping (no further requests)" at 19:42:53.

## 3. Billing check (independent of the broker's per-record costs)
The group balance printed with each quote gives the group's total spend at that moment:

| Request | Quote | "left after" | Group spend before the request (150 − left − quote) |
|---|---|---|---|
| E1R, 15:00 | 9.45 | 108.75 | 31.80 |
| B1, 19:20:48 | 4.73 | 103.87 | 41.40 (includes the open E1R reservation) |
| B2, 19:32:00 | 4.73 | 103.85 | 41.42 |
| C, 20:58:20 | 9.45 | 100.78 | 39.77 |

- **Group spend 15:00 → 20:58 = 39.77 − 31.80 = $7.97.** That is exactly E1R's recorded cost ($7.965). The unexplained-gap figure (budget/RECONCILIATION.md) stays at $10.40, so **the B attempts added no billable spend.**
- **B1 → B2 balance difference:** "left after" fell by $0.02 between the two identical B quotes. It is not attributable to B, whose records show 0.00 h and $0.00. Most likely it reflects the broker's accounting of the still-running E1R session, and it is absorbed in the check above.

## 4. Current totals
- **Confirmed spend on our sessions (broker `est_cost_usd`, all ended): $37.58.** This is the ledger total in budget/ledger.csv.
- **Group balance: ≈ $102.0. This is an estimate, not broker-verified.** It is $100.78 + the unused part of the E2 quote ($9.45 − $8.21) and assumes no other group spend since 14 Nov 20:58. The broker reports the balance only with a new quote, and none has been requested.
