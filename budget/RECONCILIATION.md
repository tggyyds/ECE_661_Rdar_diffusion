# Ledger reconciliation (2026-11-13)

**Sources compared:**
- `budget/ledger.csv`: our sessions, from `ece661 compute list` (uid yiwei.tang only).
- The group balance the broker prints on every reservation request: "Your group has $X left after this, of $150".
- Implied group spend before a request = 150 − X − quote.

| Request (UTC) | Quote | Broker "left after" | Implied group spend before | Our ledger before | Gap |
|---|---|---|---|---|---|
| 2026-11-11 01:44 (C3) | 2.03 | 137.77 | 10.20 | 10.19 | 0.01 |
| 2026-11-11 05:11 (Batch D) | 9.45 | 128.87 | 11.68 | 11.68 | 0.00 |
| 2026-11-11 18:14 → 2026-11-12 04:29 (19 D2 requests) | 9.45 | 127.60 | 12.95 | 12.89 | 0.06 |
| 2026-11-12 15:56 (D2 session) | 9.45 | 122.42 | 18.13 | 12.89 | **5.24** |
| 2026-11-13 15:00 (E1) | 9.45 | 112.29 | 28.26 | 20.79 | **7.47** |
| 2026-11-13 18:45 (E1 recovery) | 9.45 | 111.68 | 28.87 | 21.40 | 7.47 (no new gap: +0.61 = E1) |

**Findings:**
- **Up to 11 Nov 18:14 the ledger matches the broker** within rounding. The $0.06 is the broker billing Batch D at $1.27 vs our running-hours estimate of $1.215.
- **Two unexplained increases in group spend** fall in windows where none of our sessions existed:
  - +$5.24 between 2026-11-12 04:41 and 15:56 UTC;
  - +$2.23 between 2026-11-12 21:52 and 2026-11-13 15:00 UTC (7.47 − 5.24).
  - That is **$7.47 in total.** Every one of our reservations in those windows failed with `ended_at` recorded and $0 cost. `compute list` shows only our own sessions, and workspace access is not enabled for this account (HTTP 403), so this spend is not ours.
- **Most likely cause:** compute used by other members of the group, because the $150 budget is shared per group. This cannot be verified from our account, and no credential or bucket exploration was attempted.

**Consequences:**
- The ledger stays our own record: **$21.40** across our sessions, with no adjustment rows added, because these charges are not ours.
- **Budget decisions use the broker's group balance**, which is lower. Before the next request: about 150 − 28.26 − 0.61 ≈ **$121.1** (estimate). The broker prints the authoritative value with each quote.
- That leaves about $91 above the $30 reserve. A 7 h / $9.45 session fits.
- Future gaps are checked at every request: each quote's "left after" is logged, and this table is extended.

## Update 2026-11-14 (after the E1 recovery session)
| Request (UTC) | Quote | Broker "left after" | Implied group spend before | Our ledger before | Gap |
|---|---|---|---|---|---|
| 2026-11-14 15:00 (E1R pass 2) | 9.45 | 108.75 | 31.80 | 21.40 | **10.40** (+2.93) |
| 2026-11-14 19:20 / 19:32 (E2-B, while E1R ran; both no capacity) | 4.73 | 103.87 / 103.85 | 41.40 / 41.42 (includes the open E1R quote) | – | – |
| 2026-11-14 20:58 (E2, session C) | 9.45 | 100.78 | 39.77 | 29.37 | 10.40 (no new gap: +7.97 = E1R) |

- **One new unexplained increase: +$2.93** between 2026-11-13 18:45 and 2026-11-14 15:00 UTC. In that window our only requests (E1R pass 1) failed with `ended_at` recorded and $0. As before, this is most likely other group members' compute; it cannot be verified from our account.
- **E1R is fully explained:** the group balance moved by exactly our session's cost ($7.965), so the gap stayed at $10.40.
- **Unexplained total: $10.40** ($5.24 + $2.23 + $2.93). The ledger stays our own record (now **$29.37**). Budget decisions keep using the broker balance: **$100.78 after the open E2 quote** (≈ $110.2 before it).

## Update 2026-11-15 (after the E2 session)
- E2 session C (75184983) ran 6.08 h, est. cost **$8.2125** (quote $9.45). Ledger total is now **$37.58**.
- No new broker quote has been requested since, so the gap cannot be re-checked yet. The CLI has no balance command.
- **Estimated group balance:** $100.78 + 9.45 − 8.21 ≈ **$102.0**, assuming no other group spend since 20:58 UTC on 14 Nov. The next reservation's "left after" value will confirm or correct this, and this table will then be extended.

## Update 2026-11-15 (after the final-test session)
- Final-test session 3359ec80 ran 1.63 h, est. cost **$2.205** (quote $6.75). Ledger total is now **$39.78**.
- **Broker check of the earlier estimate:** the quote reported "$94.37 left after this", so the balance before the quote was **$101.12**. The earlier estimate of ≈ $102.0 was $0.9 high. That is consistent with about $0.9 of group spend outside our sessions between 03:07 and 20:01 UTC on 15 Nov (we had no session in that window).
- **Estimated group balance now:** $101.12 − 2.205 ≈ **$98.9**. This is an estimate until the next broker figure.
