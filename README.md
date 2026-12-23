# audience-half-life

How long does a Real-Time CDP audience stay true? A local, runnable
model of Adobe Real-Time CDP (RTCDP) audience definitions, built
around one failure mode: **audience staleness**. A segment is defined
once — "purchased in the last 30 days", "3+ page views in 7 days and
no purchase in 90 days" — exported, uploaded, or refreshed
infrequently, and then quietly rots. Members who qualified once but
no longer do ("ghost members") keep being targeted, people who newly
qualify are never added, and lookback windows make membership fall
off a cliff the day a qualifying event ages out.

This project implements the definition engine underneath (attribute,
frequency, recency and lookback conditions composed with AND/OR/NOT;
batch and streaming evaluation; enter/exit tracking; size estimation)
and then measures the decay: each audience's **half-life**, its ghost /
missed-qualifier curve, its **lookback-edge sensitivity**, and the
refresh cadence the decay actually justifies.

**This is not Adobe software.** It makes no Adobe API calls and uses no
employer or customer data. It simulates the *concepts* an RTCDP
consultant works with, on synthetic seeded data, so the logic can be
run, tested, and explained in an interview.

## Why this exists

"Set up the segment" is the easy part of RTCDP work. The expensive
mistakes are temporal: a weekly batch audience with a 7-day lookback
is stale before it is ever activated; a winback audience refreshed
monthly targets people whose last purchase was 120 days ago, not
31–90; a frozen CSV export keeps spending on ghost members for a
quarter. The fix is not "always stream everything" — it is knowing
each definition's decay rate and matching the evaluation cadence to
it. That is what this measures.

## Run it

```bash
python3 audience_half_life.py --demo        # small readable walkthrough
python3 audience_half_life.py --benchmark   # seeded decay benchmark
python3 audience_half_life.py --file sample_data.json
python3 -m unittest test_audience_half_life -v   # 32 tests, stdlib only
```

No dependencies, no network, no API key. Python 3.10+.

## What it does

- **Composable audience definitions** — `AttributeCondition`
  (`tier in [gold, silver]`, `lifetime_value >= 1000`),
  `EventCondition` (frequency in a lookback window: purchased in
  30d, 3+ page views in 7d, *no* purchase in 90d), and
  `RecencyCondition` (last purchase 31–90 days ago), composed with
  `And` / `Or` / `Not`. Definitions round-trip through JSON, describe
  themselves in plain English, and can `explain` why a given profile
  is or is not a member, node by node.
- **Batch evaluation** over profiles + events at any point in time,
  plus snapshot diffs and membership tracking over a timeline
  (entered / exited / retained per audience). Windows are inclusive
  (`[now − lookback, now]`), future events never count, duplicate
  event IDs count once, orphan events are counted, not merged.
- **Streaming evaluation** — events fed one at a time produce
  entered/exited changes immediately; `tick(now)` advances time so
  lookback expiries eject members even when no event arrives (that
  tick is where ghost members are caught leaving); late events are
  evaluated at arrival time on a monotonic clock; attribute updates
  can move membership with no behavioural event at all.
- **Audience size estimation** from a deterministic profile sample
  with a 95% interval, and pairwise audience overlap (Jaccard) —
  the checks you run before activating.
- **The staleness toolkit** — decay curves for a frozen list
  (precision/recall/F1, ghost members, missed qualifiers, retention),
  audience half-life (days until half the original members no longer
  qualify, interpolated from the daily curve), lookback-edge
  sensitivity (membership swing if every window shifts by one day),
  and a refresh-cadence simulator that prices daily vs weekly vs
  monthly vs never in ghost + missed member-days.

Four audiences are defined, deliberately spanning window types:
`recent_purchasers` (30d), `engaged_non_purchasers` (3+ views/7d AND
no purchase/90d), `high_value_active` (attribute AND (30d purchase OR
2+ cart adds/14d)), and `winback_lapsed` (recency band 31–90d AND
tier).

## Measured: how fast a frozen list rots

Seeded benchmark (`--benchmark`, seed 42): 500 people with episodic
behaviour archetypes (browsing bursts, new entrants, churners,
seasonal buyers, occasional buyers, dormant), 14,723 events over a
180-day timeline, ~20% of events arriving 1–3 days late. Planted truth
at each day is the definitions applied to the complete event history;
the dynamic system sees only events that have arrived, and the static
baseline is the day-0 list frozen and never refreshed (229 audience
memberships across the four audiences).

| Day | Dynamic P / R / F1 | Frozen list P / R / F1 | Ghost members | Missed new qualifiers |
| ---: | --- | --- | ---: | ---: |
| 0 | 1.000 / 0.975 / 0.987 | 1.000 / 0.975 / 0.987 | 0 | 0 |
| 7 | 0.996 / 0.972 / 0.984 | 0.860 / 0.779 / 0.817 | 32 | 50 |
| 14 | 0.992 / 0.984 / 0.988 | 0.734 / 0.656 / 0.693 | 61 | 86 |
| 30 | 1.000 / 0.996 / 0.998 | 0.489 / 0.438 / 0.462 | 117 | 143 |
| 60 | 0.996 / 0.987 / 0.991 | 0.197 / 0.194 / 0.195 | 184 | 185 |
| 90 | 0.995 / 0.978 / 0.986 | 0.100 / 0.125 / 0.111 | 206 | 160 |

By day 90, 206 of the 229 frozen memberships are ghosts — the list is
90% waste — while 160 people who newly qualify were never added.
Dynamic evaluation stays at F1 ≥ 0.984 throughout; its only error is
late-arriving events, which mostly cost recall, not precision.

**Audience half-life** (days until half the day-0 members no longer
qualify): engaged non-purchasers **14.7d**, high-value active
**21.0d**, winback lapsed **29.0d**, recent purchasers **35.8d**.
The 7-day-frequency audience rots more than twice as fast as the
30-day purchase audience — one refresh cadence for both is wrong for
at least one of them. (Seed 7: 17.8d vs 38.2d; the ordering is stable,
the exact days are synthetic.)

**Refresh cadence vs wrong targeting** over 90 days, where a refresh
sees only arrived data (so even daily keeps a small late-data error):

| Cadence | Refreshes | Ghost member-days | Missed member-days | Total error-days |
| --- | ---: | ---: | ---: | ---: |
| Daily | 91 | 24 | 345 | 369 |
| Weekly | 13 | 2,187 | 2,212 | 4,399 |
| Every 14d | 7 | 3,872 | 3,764 | 7,636 |
| Monthly | 4 | 6,951 | 7,054 | 14,005 |
| Never (static) | 1 | 12,585 | 13,450 | 26,035 |

Weekly refresh cuts error ~6× versus never; daily cuts it another
~12× versus weekly. Whether that last step is worth streaming
infrastructure is exactly the conversation the half-life numbers
inform.

**Lookback-edge sensitivity** at day 0: shifting every window by one
day swings `engaged_non_purchasers` membership by 15.9% (+3/−4 of 44)
but `recent_purchasers` by only 3.2%. Short frequency windows have
cliff edges — a one-day ingestion delay moves real people in and out
of targeting — which is why edge behaviour has to be designed, not
discovered in production.

Also verified in the benchmark: the streaming replay (837 enters, 886
exits after day 0) matches batch membership exactly at every
evaluation day, and 10%-sample size estimates land inside their 95%
intervals (e.g. recent purchasers estimated 90, CI 39.5–140.5, actual
94 — the interval is honestly wide at that sample size, which is
itself the lesson).

One honesty note: dynamic precision/recall near 1.0 is expected by
construction — truth is the same definitions over the complete event
history, so the dynamic system can only lose points to late data.
The measured quantities are the frozen list's decay, the half-lives,
the edge sensitivity, and the cadence trade-off.

## Architecture

```
profiles (attributes) ─┐
                       ├─▶ condition tree (attribute / frequency /
events (timestamped,   │    recency, AND / OR / NOT)
  some arriving late) ─┘         │
                    ┌────────────┼─────────────────┐
                    ▼            ▼                 ▼
              batch eval    streaming eval    size estimation
              + snapshots   enter/exit +      + overlap
              + diffs       time ticks
                    └────────────┼─────────────────┘
                                 ▼
              staleness toolkit: decay curve, half-life,
              edge sensitivity, refresh-cadence simulation
```

Single file, `audience_half_life.py`; tests in
`test_audience_half_life.py` (32 tests: validation, condition
semantics and window boundaries, composition, JSON round-trip,
explain, batch/streaming agreement, tick expiry, late/duplicate
events, size estimation, decay/half-life/edge/cadence math, benchmark
invariants, seeded reproducibility).

## Limits — say this in an interview

This is a local simulation of RTCDP *concepts*, not Adobe Real-Time
CDP itself. There is no Adobe API, no profile store, no identity
resolution (profiles arrive already unified — that is a separate
project), no streaming ingestion infrastructure, no destination
activation, and no real customer data: every record is synthetic and
seeded, behaviour is day-granular, and the archetypes are invented,
so the half-life numbers demonstrate the method, not any real
audience's decay rate. Real RTCDP work adds segment evaluation
scheduling in the platform (batch vs streaming vs edge), profile
merge policies, consent/governance labels, destination mapping, and
activation frequency caps, none of which this models. What it does
show is the logic underneath: how lookback/frequency/recency
definitions actually evaluate, why membership must be re-evaluated as
time passes and not only as events arrive, and how to put a number —
a half-life — on "this audience needs streaming, that one is fine
weekly."

## Skills this shows

Adobe Real-Time CDP concepts (audience definitions, lookback windows,
batch vs streaming segmentation, audience size estimation), Adobe
Experience Platform profile/event model, Python, unit testing,
benchmarking against a baseline, decay/cadence analysis. All are on
the author's resume; no employer data, systems, or proprietary
configuration are used here.
