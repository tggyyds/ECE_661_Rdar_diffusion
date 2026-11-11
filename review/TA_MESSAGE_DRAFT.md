<!-- DRAFT — not sent. Send only after the student approves. Figures from budget/ledger.csv (broker records), updated 2026-11-11 after C3. -->

**Subject:** ECE 661 — unreliable TPU v6e-1 capacity across the allowed zones

Hi,

I'm doing the ECE 661 project on lightweight diffusion models for radar point-cloud enhancement. TPU v6e-1 availability through the `ece661` CLI has been very uneven over the past few days, and I'd like to know whether there is a more reliable way to get a session.

**What happened (6–10 Nov US Eastern, all v6e-1 requests from the broker records):**
- **35 requests, 7 sessions.** All 7 working sessions were flex in europe-west4-a.
- **Overnight 9–10 Nov (US Eastern): 16 requests, 1 session.** All 5 allowed zones were tried at least once:
  - Flex requests in europe-west4-a, us-east5-a, us-east5-b and southamerica-west1-a mostly ended with `ZONE_RESOURCE_POOL_EXHAUSTED` after the ~10-minute capacity wait. One us-east5-a request failed with `INTERNAL_ERROR` instead.
  - us-central1-b refused immediately with HTTP 409.
- **Daytime 10 Nov:** at 10–11:30 AM ET, two flex requests in europe-west4-a both got a session on the first try. At about 1:30 PM ET and again at about 5:10 PM ET, europe-west4-a and southamerica-west1-a both failed with `ZONE_RESOURCE_POOL_EXHAUSTED` (4 requests, 0 sessions). At 8:44 PM ET a europe-west4-a flex request succeeded on the first try.
- **On-demand has never given a usable session (5 attempts):**
  - Two were refused with 409.
  - Two were allocated but failed within ~3 minutes, before or just after SSH became available.
  - One, in europe-west4-a on 10 Nov, failed with `ZONE_RESOURCE_POOL_EXHAUSTED` within a minute.
- **Cost of the failures:** only a few cents. I sent one request at a time and closed each before the next. Total spend so far is $11.68.

**Where the project stands:** the main training run, the large-baseline evaluation and the latency benchmark are now done. Any remaining TPU work would be short sessions (under about 1.5 hours each), so predictable access matters more than long sessions.

**Questions:**
1. Are there times of day, or zones, where v6e-1 capacity is known to be more reliable for course accounts?
2. Is there any reservation, queue or priority mechanism for course projects, or a recommended retry strategy beyond submitting single flex requests?
3. If capacity becomes unavailable again near the deadline, is there another approved option? For example, a different accelerator type, or reduced-scope results with the limitation documented.

I can send the session IDs and timestamps if they would help.

Thanks,
Yiwei Tang (yt250)
