<!-- DRAFT — not sent. Send only after the student approves. Figures from budget/ledger.csv (broker records). -->

**Subject:** ECE 661 — repeated TPU v6e-1 capacity failures across all allowed zones

Hi,

I'm doing the ECE 661 project on lightweight diffusion models for radar point-cloud enhancement. Over the last few days I've mostly been unable to get a TPU v6e-1 session through the `ece661` CLI, and I'd like to know whether there is a more reliable way to get one.

**What happened (6–10 Nov, all v6e-1 requests from the broker records):**
- **28 requests, 4 sessions.** All 4 working sessions were flex in europe-west4-a.
- **10 Nov alone: 16 requests, 1 session.** All 5 allowed zones were tried at least once:
  - Flex requests in europe-west4-a, us-east5-a, us-east5-b and southamerica-west1-a mostly ended with `ZONE_RESOURCE_POOL_EXHAUSTED` after the ~10-minute capacity wait. One us-east5-a request failed with `INTERNAL_ERROR` instead.
  - us-central1-b refused immediately with HTTP 409.
- **On-demand has never given a usable session (5 attempts):**
  - Two were refused with 409.
  - Two were allocated but failed within ~3 minutes, before or just after SSH became available.
  - One, in europe-west4-a on 10 Nov, failed with `ZONE_RESOURCE_POOL_EXHAUSTED` within a minute.
- **Cost of the failures:** only a few cents. I sent one request at a time and closed each before the next. Total spend so far is $6.95.

**Effect on the project:** the remaining work needs one ~2 h evaluation session and one ~2.5 h training session. One is the evaluation of the large SD2-based baseline; the other finishes the main Tiny-S training run. The code for both is ready, so the bottleneck is TPU access, not budget or code.

**Questions:**
1. Are there times of day, or zones, where v6e-1 capacity is known to be more reliable for course accounts?
2. Is there any reservation, queue or priority mechanism for course projects, or a recommended retry strategy beyond submitting single flex requests?
3. If capacity stays unavailable, is there another approved option for the remaining evaluation and training? For example, a different accelerator type, or reduced-scope results with the limitation documented.

I can send the session IDs and timestamps if they would help.

Thanks,
Yiwei Tang (yt250)
