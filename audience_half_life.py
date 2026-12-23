#!/usr/bin/env python3
"""audience-half-life — how long does an RTCDP audience stay true?

A local model of Adobe Real-Time CDP (RTCDP) audience definitions,
built around ONE failure mode: audience staleness. A segment is defined
once ("purchased in the last 30 days", "3+ page views in 7 days and no
purchase in 90 days"), exported or refreshed infrequently, and then
quietly rots — members who qualified once but no longer do ("ghost
members") keep being targeted, while people who newly qualify are
never added. Lookback windows make this worse at the edges: membership
falls off a cliff the day a qualifying event ages out of the window.

This project implements the definition engine underneath (attribute,
frequency, recency and lookback conditions composed with AND/OR/NOT;
batch and streaming evaluation; enter/exit tracking; size estimation)
and then measures the decay: each audience's half-life, its ghost /
missed-qualifier curve, its lookback-edge sensitivity, and what
refresh cadence (streaming vs weekly vs monthly vs never) the decay
actually justifies.

This is NOT Adobe software and makes no Adobe API calls. It is a
stdlib-only simulation of RTCDP *concepts* on synthetic seeded data.
No employer data, no real customer data.

Run:
    python3 audience_half_life.py --demo        # small readable walkthrough
    python3 audience_half_life.py --benchmark   # seeded decay benchmark
    python3 audience_half_life.py --file sample_data.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field

DAY = 86400
BASE_TIME = 1_800_000_000  # day 0 of the simulated timeline

EVENT_TYPES = {"page_view", "search", "cart_add", "cart_abandon",
               "purchase", "email_open", "app_open"}


class SchemaError(ValueError):
    """Raised when a record or definition does not match the schema."""


# ---------------------------------------------------------------------------
# Records: profiles (attributes) + events (behaviour over time)
# ---------------------------------------------------------------------------

def validate_profile(rec) -> dict:
    if not isinstance(rec, dict):
        raise SchemaError("profile must be an object")
    for required in ("profile_id", "attributes"):
        if required not in rec:
            raise SchemaError(f"profile missing required field: {required}")
    if not isinstance(rec["profile_id"], str) or not rec["profile_id"].strip():
        raise SchemaError("profile_id must be a non-empty string")
    if not isinstance(rec["attributes"], dict):
        raise SchemaError("attributes must be an object")
    return {"profile_id": rec["profile_id"], "attributes": dict(rec["attributes"])}


def validate_event(rec) -> dict:
    if not isinstance(rec, dict):
        raise SchemaError("event must be an object")
    for required in ("event_id", "profile_id", "event_type", "timestamp"):
        if required not in rec:
            raise SchemaError(f"event missing required field: {required}")
    if rec["event_type"] not in EVENT_TYPES:
        raise SchemaError(f"unknown event_type: {rec['event_type']!r}")
    if not isinstance(rec["timestamp"], (int, float)):
        raise SchemaError("timestamp must be a number (epoch seconds)")
    out = dict(rec)
    out.setdefault("properties", {})
    if not isinstance(out["properties"], dict):
        raise SchemaError("properties must be an object")
    return out


class _Context:
    """Per-profile evaluation context: attributes + event timestamps
    indexed by type (sorted, so lookback counts are bisect lookups).
    Duplicate event_ids are counted once — a replayed event must not
    inflate a frequency condition."""

    def __init__(self, profile, events=()):
        self.profile = validate_profile(profile)
        self.timestamps = defaultdict(list)   # event_type -> sorted [ts]
        self._seen_event_ids = set()
        for raw in events:
            self.add_event(raw)
        for ts_list in self.timestamps.values():
            ts_list.sort()

    @property
    def profile_id(self):
        return self.profile["profile_id"]

    def add_event(self, raw_event) -> bool:
        """Add an event; returns False if it was a duplicate event_id."""
        ev = validate_event(raw_event)
        if ev["event_id"] in self._seen_event_ids:
            return False
        self._seen_event_ids.add(ev["event_id"])
        bisect.insort(self.timestamps[ev["event_type"]], ev["timestamp"])
        return True

    def count_in_window(self, event_type, now, lookback_days) -> int:
        """Events in the inclusive window [now - lookback, now].
        Future events never count."""
        ts_list = self.timestamps.get(event_type, [])
        lo = bisect.bisect_left(ts_list, now - lookback_days * DAY)
        hi = bisect.bisect_right(ts_list, now)
        return hi - lo

    def last_event_age_days(self, event_type, now):
        """Age in days of the most recent event at or before `now`,
        or None if there is none."""
        ts_list = self.timestamps.get(event_type, [])
        idx = bisect.bisect_right(ts_list, now)
        if idx == 0:
            return None
        return (now - ts_list[idx - 1]) / DAY


# ---------------------------------------------------------------------------
# Audience definitions: composable conditions (AND / OR / NOT)
# ---------------------------------------------------------------------------

class Condition:
    """Base class. Every condition can evaluate, describe itself in
    plain English, and round-trip through JSON (the way a segment
    definition would be stored / reviewed / versioned)."""

    def evaluate(self, ctx: _Context, now) -> bool:
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

    def explain(self, ctx: _Context, now) -> dict:
        return {"condition": self.describe(), "result": self.evaluate(ctx, now)}


@dataclass
class AttributeCondition(Condition):
    """e.g. tier in [gold, silver], lifetime_value >= 1000, city == Austin."""
    field_name: str
    op: str
    value: object = None

    OPS = {"eq", "ne", "gt", "gte", "lt", "lte", "in", "not_in",
           "exists", "not_exists"}

    def __post_init__(self):
        if self.op not in self.OPS:
            raise SchemaError(f"unknown attribute operator: {self.op!r}")
        if self.op in ("in", "not_in") and not isinstance(self.value, (list, tuple, set)):
            raise SchemaError(f"operator {self.op} needs a list value")

    def evaluate(self, ctx, now):
        attrs = ctx.profile["attributes"]
        if self.op == "exists":
            return self.field_name in attrs
        if self.op == "not_exists":
            return self.field_name not in attrs
        if self.field_name not in attrs:
            return False  # missing attribute never satisfies a comparison
        actual = attrs[self.field_name]
        try:
            if self.op == "eq":
                return actual == self.value
            if self.op == "ne":
                return actual != self.value
            if self.op == "gt":
                return actual > self.value
            if self.op == "gte":
                return actual >= self.value
            if self.op == "lt":
                return actual < self.value
            if self.op == "lte":
                return actual <= self.value
            if self.op == "in":
                return actual in self.value
            if self.op == "not_in":
                return actual not in self.value
        except TypeError:
            return False  # e.g. comparing a string attribute with a number
        return False

    def describe(self):
        if self.op in ("exists", "not_exists"):
            return f"{self.field_name} {self.op}"
        return f"{self.field_name} {self.op} {self.value!r}"

    def to_dict(self):
        value = sorted(self.value) if isinstance(self.value, set) else self.value
        return {"type": "attribute", "field": self.field_name,
                "op": self.op, "value": value}


@dataclass
class EventCondition(Condition):
    """Frequency inside a lookback window.

    EventCondition("purchase", lookback_days=30)            -> purchased in last 30d
    EventCondition("page_view", 7, min_count=3)             -> 3+ page views in 7d
    EventCondition("purchase", 90, min_count=0, max_count=0)-> no purchase in 90d
    """
    event_type: str
    lookback_days: float
    min_count: int = 1
    max_count: int | None = None

    def __post_init__(self):
        if self.event_type not in EVENT_TYPES:
            raise SchemaError(f"unknown event_type: {self.event_type!r}")
        if self.lookback_days < 0:
            raise SchemaError("lookback_days must be >= 0")
        if self.min_count < 0:
            raise SchemaError("min_count must be >= 0")
        if self.max_count is not None and self.max_count < self.min_count:
            raise SchemaError("max_count must be >= min_count")

    def evaluate(self, ctx, now):
        count = ctx.count_in_window(self.event_type, now, self.lookback_days)
        if count < self.min_count:
            return False
        if self.max_count is not None and count > self.max_count:
            return False
        return True

    def describe(self):
        window = f"in last {self.lookback_days:g}d"
        if self.max_count == 0:
            return f"no {self.event_type} {window}"
        if self.max_count is not None:
            return f"{self.min_count}-{self.max_count} {self.event_type} {window}"
        if self.min_count == 1:
            return f"{self.event_type} {window}"
        return f"{self.min_count}+ {self.event_type} {window}"

    def to_dict(self):
        return {"type": "event", "event_type": self.event_type,
                "lookback_days": self.lookback_days,
                "min_count": self.min_count, "max_count": self.max_count}


@dataclass
class RecencyCondition(Condition):
    """Age of the most recent event: e.g. last purchase 31-90 days ago
    (a winback band — too recent is not lapsed, too old is gone)."""
    event_type: str
    min_days_ago: float | None = None
    max_days_ago: float | None = None

    def __post_init__(self):
        if self.event_type not in EVENT_TYPES:
            raise SchemaError(f"unknown event_type: {self.event_type!r}")
        # min_days_ago > max_days_ago is an empty band: it simply never
        # matches (boundary-sensitivity narrowing can produce one).

    def evaluate(self, ctx, now):
        age = ctx.last_event_age_days(self.event_type, now)
        if age is None:
            return False  # never happened -> no recency band matches
        if self.min_days_ago is not None and age < self.min_days_ago:
            return False
        if self.max_days_ago is not None and age > self.max_days_ago:
            return False
        return True

    def describe(self):
        if self.min_days_ago is not None and self.max_days_ago is not None:
            return (f"last {self.event_type} {self.min_days_ago:g}-"
                    f"{self.max_days_ago:g}d ago")
        if self.max_days_ago is not None:
            return f"last {self.event_type} within {self.max_days_ago:g}d"
        return f"last {self.event_type} at least {self.min_days_ago:g}d ago"

    def to_dict(self):
        return {"type": "recency", "event_type": self.event_type,
                "min_days_ago": self.min_days_ago,
                "max_days_ago": self.max_days_ago}


@dataclass
class And(Condition):
    conditions: list

    def evaluate(self, ctx, now):
        return all(c.evaluate(ctx, now) for c in self.conditions)

    def describe(self):
        return "(" + " AND ".join(c.describe() for c in self.conditions) + ")"

    def to_dict(self):
        return {"type": "and", "conditions": [c.to_dict() for c in self.conditions]}

    def explain(self, ctx, now):
        return {"condition": self.describe(), "result": self.evaluate(ctx, now),
                "children": [c.explain(ctx, now) for c in self.conditions]}


@dataclass
class Or(Condition):
    conditions: list

    def evaluate(self, ctx, now):
        return any(c.evaluate(ctx, now) for c in self.conditions)

    def describe(self):
        return "(" + " OR ".join(c.describe() for c in self.conditions) + ")"

    def to_dict(self):
        return {"type": "or", "conditions": [c.to_dict() for c in self.conditions]}

    def explain(self, ctx, now):
        return {"condition": self.describe(), "result": self.evaluate(ctx, now),
                "children": [c.explain(ctx, now) for c in self.conditions]}


@dataclass
class Not(Condition):
    condition: Condition

    def evaluate(self, ctx, now):
        return not self.condition.evaluate(ctx, now)

    def describe(self):
        return f"NOT {self.condition.describe()}"

    def to_dict(self):
        return {"type": "not", "condition": self.condition.to_dict()}

    def explain(self, ctx, now):
        return {"condition": self.describe(), "result": self.evaluate(ctx, now),
                "children": [self.condition.explain(ctx, now)]}


def condition_from_dict(data) -> Condition:
    if not isinstance(data, dict) or "type" not in data:
        raise SchemaError("condition must be an object with a 'type'")
    kind = data["type"]
    if kind == "attribute":
        return AttributeCondition(data["field"], data["op"], data.get("value"))
    if kind == "event":
        return EventCondition(data["event_type"], data["lookback_days"],
                              data.get("min_count", 1), data.get("max_count"))
    if kind == "recency":
        return RecencyCondition(data["event_type"], data.get("min_days_ago"),
                                data.get("max_days_ago"))
    if kind == "and":
        return And([condition_from_dict(c) for c in data["conditions"]])
    if kind == "or":
        return Or([condition_from_dict(c) for c in data["conditions"]])
    if kind == "not":
        return Not(condition_from_dict(data["condition"]))
    raise SchemaError(f"unknown condition type: {kind!r}")


@dataclass
class AudienceDefinition:
    name: str
    condition: Condition
    description: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaError("audience name must be a non-empty string")

    def to_dict(self):
        return {"name": self.name, "description": self.description,
                "condition": self.condition.to_dict()}

    @classmethod
    def from_dict(cls, data):
        return cls(data["name"], condition_from_dict(data["condition"]),
                   data.get("description", ""))


# The three audiences whose decay the benchmark measures. Note the very
# different lookback windows: 7d frequency, 30d recency, 90d absence —
# they should rot at very different speeds, which is the point.
AUDIENCES = [
    AudienceDefinition(
        "recent_purchasers",
        EventCondition("purchase", lookback_days=30),
        "Purchased in the last 30 days."),
    AudienceDefinition(
        "engaged_non_purchasers",
        And([EventCondition("page_view", lookback_days=7, min_count=3),
             EventCondition("purchase", lookback_days=90,
                            min_count=0, max_count=0)]),
        "3+ page views in 7 days and no purchase in 90 days."),
    AudienceDefinition(
        "high_value_active",
        And([AttributeCondition("lifetime_value", "gte", 1000),
             Or([EventCondition("purchase", lookback_days=30),
                 EventCondition("cart_add", lookback_days=14, min_count=2)])]),
        "Lifetime value >= 1000 and (purchased in 30d or 2+ cart adds in 14d)."),
    AudienceDefinition(
        "winback_lapsed",
        And([RecencyCondition("purchase", min_days_ago=31, max_days_ago=90),
             AttributeCondition("tier", "in", ["gold", "silver"])]),
        "Gold/silver member whose last purchase was 31-90 days ago."),
]
AUDIENCES_BY_NAME = {a.name: a for a in AUDIENCES}


# ---------------------------------------------------------------------------
# Batch evaluation, snapshots, enter/exit diffs
# ---------------------------------------------------------------------------

def build_contexts(profiles, events):
    """Returns ({profile_id: _Context}, orphan_events). Events for a
    profile we do not have are orphans: counted, never silently merged."""
    contexts = {}
    for raw in profiles:
        profile = validate_profile(raw)
        contexts[profile["profile_id"]] = _Context(profile)
    orphans = []
    for raw in events:
        ev = validate_event(raw)
        ctx = contexts.get(ev["profile_id"])
        if ctx is None:
            orphans.append(ev)
        else:
            ctx.add_event(ev)
    return contexts, orphans


def evaluate_batch(profiles, events, audiences, now) -> dict:
    """Batch segmentation: {audience_name: set(profile_id)} at time `now`,
    using only events at or before `now` (future events never count)."""
    contexts, _ = build_contexts(profiles, events)
    return evaluate_contexts(contexts, audiences, now)


def evaluate_contexts(contexts, audiences, now) -> dict:
    return {
        aud.name: {pid for pid, ctx in contexts.items()
                   if aud.condition.evaluate(ctx, now)}
        for aud in audiences
    }


def evaluate_condition(condition, profile, events, now) -> bool:
    return condition.evaluate(_Context(profile, events), now)


def explain_membership(audience, profile, events, now) -> dict:
    """Why is / isn't this profile in the audience? Nested condition tree
    with a boolean at every node — the first thing you want when a
    stakeholder asks why someone got (or missed) a campaign."""
    ctx = _Context(profile, events)
    return {"audience": audience.name, "profile_id": ctx.profile_id,
            "member": audience.condition.evaluate(ctx, now),
            "explanation": audience.condition.explain(ctx, now)}


def diff_membership(before: dict, after: dict) -> dict:
    """Enter/exit between two batch snapshots:
    {audience: {"entered": set, "exited": set, "retained": set}}."""
    out = {}
    for name in sorted(set(before) | set(after)):
        b, a = before.get(name, set()), after.get(name, set())
        out[name] = {"entered": a - b, "exited": b - a, "retained": a & b}
    return out


def track_membership_over_time(profiles, events, audiences, eval_times):
    """Batch snapshots at each eval time plus the enter/exit transitions
    between consecutive snapshots. Returns (snapshots, transitions)
    where snapshots is [(time, {audience: set})]."""
    contexts, _ = build_contexts(profiles, events)
    snapshots, transitions = [], []
    previous = None
    for now in eval_times:
        members = evaluate_contexts(contexts, audiences, now)
        snapshots.append((now, members))
        if previous is not None:
            transitions.append((now, diff_membership(previous, members)))
        previous = members
    return snapshots, transitions


# ---------------------------------------------------------------------------
# Streaming evaluation: membership changes as events arrive (+ time ticks)
# ---------------------------------------------------------------------------

class StreamingAudienceEngine:
    """Streaming/edge-style evaluation. Feed events one at a time and get
    entered/exited changes immediately. Two subtleties this models:

    * Lookback windows expire with the passage of time even when NO new
      event arrives, so `tick(now)` re-evaluates everyone — that tick is
      where ghost members are caught leaving.
    * Late events (arrived_at after their timestamp) are evaluated at
      arrival time on a monotonic clock, never by rewinding time.
    """

    def __init__(self, profiles, audiences, start_time=None):
        self.audiences = list(audiences)
        self.contexts = {}
        for raw in profiles:
            profile = validate_profile(raw)
            self.contexts[profile["profile_id"]] = _Context(profile)
        self.membership = {aud.name: set() for aud in self.audiences}
        self.history = []          # (timestamp, audience, profile_id, entered|exited)
        self.clock = start_time
        self.orphan_events = 0
        self.duplicate_events = 0
        if start_time is not None:
            self.tick(start_time)

    def _reevaluate(self, profile_id, now) -> list:
        ctx = self.contexts[profile_id]
        changes = []
        for aud in self.audiences:
            inside = aud.condition.evaluate(ctx, now)
            was = profile_id in self.membership[aud.name]
            if inside and not was:
                self.membership[aud.name].add(profile_id)
                changes.append((aud.name, profile_id, "entered"))
                self.history.append((now, aud.name, profile_id, "entered"))
            elif was and not inside:
                self.membership[aud.name].discard(profile_id)
                changes.append((aud.name, profile_id, "exited"))
                self.history.append((now, aud.name, profile_id, "exited"))
        return changes

    def process_event(self, raw_event, arrived_at=None) -> list:
        ev = validate_event(raw_event)
        ctx = self.contexts.get(ev["profile_id"])
        if ctx is None:
            self.orphan_events += 1
            return []
        if not ctx.add_event(ev):
            self.duplicate_events += 1
            return []
        when = arrived_at if arrived_at is not None else ev["timestamp"]
        if self.clock is None or when > self.clock:
            self.clock = when
        return self._reevaluate(ev["profile_id"], self.clock)

    def update_attributes(self, profile_id, attributes, now) -> list:
        """Profile attribute update (e.g. tier upgrade) can move someone
        into/out of an audience with no behavioural event at all."""
        ctx = self.contexts[profile_id]
        ctx.profile["attributes"].update(attributes)
        if self.clock is None or now > self.clock:
            self.clock = now
        return self._reevaluate(profile_id, self.clock)

    def tick(self, now) -> list:
        """Advance time; window expiries eject members even in silence."""
        if self.clock is not None and now < self.clock:
            raise ValueError("tick cannot move the clock backwards")
        self.clock = now
        changes = []
        for pid in sorted(self.contexts):
            changes.extend(self._reevaluate(pid, now))
        return changes


# ---------------------------------------------------------------------------
# Audience size estimation + overlap (before you activate)
# ---------------------------------------------------------------------------

def estimate_audience_size(profiles, events, audience, now,
                           sample_fraction=0.1, seed=42) -> dict:
    """Estimate audience size from a deterministic sample of profiles,
    with a 95% interval (normal approximation + finite-population
    correction) — the 'how big will this segment be?' check you run
    before activating, without evaluating the whole profile store."""
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1]")
    contexts, _ = build_contexts(profiles, events)
    ids = sorted(contexts)
    n_total = len(ids)
    if n_total == 0:
        return {"population": 0, "sampled": 0, "sample_members": 0,
                "estimated_size": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    n_sample = max(1, round(n_total * sample_fraction))
    sampled = random.Random(seed).sample(ids, n_sample)
    sample_members = sum(1 for pid in sampled
                         if audience.condition.evaluate(contexts[pid], now))
    p_hat = sample_members / n_sample
    estimate = p_hat * n_total
    if n_sample >= n_total:
        margin = 0.0
    else:
        se = math.sqrt(p_hat * (1 - p_hat) / n_sample
                       * (1 - n_sample / n_total))
        margin = 1.96 * se * n_total
    return {"population": n_total, "sampled": n_sample,
            "sample_members": sample_members,
            "estimated_size": round(estimate, 1),
            "ci95_low": round(max(0.0, estimate - margin), 1),
            "ci95_high": round(min(float(n_total), estimate + margin), 1)}


def audience_overlap(members: dict) -> dict:
    """Pairwise overlap counts + Jaccard between audiences — two
    audiences that overlap 90% are one campaign wearing two hats."""
    out = {}
    names = sorted(members)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = len(members[a] & members[b])
            union = len(members[a] | members[b])
            out[f"{a} ∩ {b}"] = {
                "overlap": inter,
                "jaccard": round(inter / union, 4) if union else 0.0}
    return out


# ---------------------------------------------------------------------------
# The staleness toolkit: ghost members, decay curves, half-life,
# lookback-edge sensitivity, refresh-cadence simulation
# ---------------------------------------------------------------------------

def _precision_recall_f1(predicted: set, truth: set):
    tp = len(predicted & truth)
    fp = len(predicted - truth)   # ghost members: targeted, no longer qualify
    fn = len(truth - predicted)   # missed qualifiers
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"tp": tp, "ghost_members": fp, "missed_qualifiers": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4)}


def decay_curve(frozen_members: dict, truth_by_day: dict) -> dict:
    """Score a frozen (day-0) audience list against truth on later days.
    truth_by_day: {day: {audience: set}}. Returns per-audience rows with
    precision/recall/F1, ghost members, missed qualifiers, and retention
    (share of the original list that still qualifies)."""
    out = {}
    for name, frozen in frozen_members.items():
        rows = []
        for day in sorted(truth_by_day):
            truth = truth_by_day[day][name]
            row = {"day": day, "truth_size": len(truth),
                   "frozen_size": len(frozen),
                   "retention": round(len(frozen & truth) / len(frozen), 4)
                   if frozen else 1.0}
            row.update(_precision_recall_f1(frozen, truth))
            rows.append(row)
        out[name] = rows
    return out


def audience_half_life(decay_rows, threshold=0.5):
    """First day (linearly interpolated) at which retention of the
    original members falls to `threshold` — the audience's half-life.
    None if it never decays that far inside the observed window."""
    previous = None
    for row in decay_rows:
        if row["retention"] <= threshold:
            if previous is None:
                return float(row["day"])
            span = previous["retention"] - row["retention"]
            if span <= 0:
                return float(row["day"])
            frac = (previous["retention"] - threshold) / span
            return round(previous["day"] + frac * (row["day"] - previous["day"]), 1)
        previous = row
    return None


def boundary_sensitivity(profiles, events, audience, now, shift_days=1) -> dict:
    """Lookback-edge effect: how many members flip if every lookback /
    recency window in the definition were `shift_days` wider or
    narrower? A definition whose membership swings wildly on a 1-day
    shift has a cliff edge — small ingestion delays move real people
    in and out of targeting."""

    def shifted(condition, delta):
        if isinstance(condition, EventCondition):
            return EventCondition(condition.event_type,
                                  max(0, condition.lookback_days + delta),
                                  condition.min_count, condition.max_count)
        if isinstance(condition, RecencyCondition):
            # Widening a recency band expands both ends; narrowing
            # contracts both ends (possibly to an empty band).
            return RecencyCondition(
                condition.event_type,
                None if condition.min_days_ago is None
                else max(0, condition.min_days_ago - delta),
                None if condition.max_days_ago is None
                else max(0, condition.max_days_ago + delta))
        if isinstance(condition, And):
            return And([shifted(c, delta) for c in condition.conditions])
        if isinstance(condition, Or):
            return Or([shifted(c, delta) for c in condition.conditions])
        if isinstance(condition, Not):
            return Not(shifted(condition.condition, delta))
        return condition  # attribute conditions have no window to shift

    contexts, _ = build_contexts(profiles, events)
    base = {pid for pid, ctx in contexts.items()
            if audience.condition.evaluate(ctx, now)}
    wider = {pid for pid, ctx in contexts.items()
             if shifted(audience.condition, shift_days).evaluate(ctx, now)}
    narrower = {pid for pid, ctx in contexts.items()
                if shifted(audience.condition, -shift_days).evaluate(ctx, now)}
    return {"audience": audience.name, "members": len(base),
            "gained_if_window_wider": len(wider - base),
            "lost_if_window_narrower": len(base - narrower),
            "edge_swing_pct": round(
                100 * (len(wider - base) + len(base - narrower))
                / len(base), 1) if base else 0.0}


def simulate_refresh_cadence(truth_by_day: dict, cadence_days,
                             start_day=0, end_day=90,
                             snapshot_by_day=None) -> dict:
    """What does a refresh cadence cost in wrong targeting?

    The audience list is rebuilt every `cadence_days` (None = never,
    the frozen static list) and held between refreshes. A refresh sees
    `snapshot_by_day[day]` — in the benchmark that is membership from
    events that have actually arrived, so even a daily refresh keeps a
    small late-data error. Error is accumulated as ghost member-days +
    missed member-days over the horizon, alongside the number of
    refreshes paid for: the streaming-vs-batch trade in one table."""
    if snapshot_by_day is None:
        snapshot_by_day = truth_by_day
    audiences = sorted(next(iter(truth_by_day.values())))
    refresh_days = [start_day]
    if cadence_days is not None:
        day = start_day + cadence_days
        while day <= end_day:
            refresh_days.append(day)
            day += cadence_days
    ghost_days = missed_days = 0
    current = None
    for day in range(start_day, end_day + 1):
        if day in refresh_days:
            current = snapshot_by_day[day]
        for name in audiences:
            ghost_days += len(current[name] - truth_by_day[day][name])
            missed_days += len(truth_by_day[day][name] - current[name])
    return {"cadence_days": cadence_days, "refreshes": len(refresh_days),
            "ghost_member_days": ghost_days,
            "missed_member_days": missed_days,
            "error_member_days": ghost_days + missed_days}


# ---------------------------------------------------------------------------
# Synthetic seeded timeline with planted truth + late-arriving events
# ---------------------------------------------------------------------------

def generate_synthetic(seed=42, n_people=500, start_day=-90, end_day=90):
    """Plant n_people with EPISODIC behaviour archetypes — activity comes
    in bursts and seasons that start and end, so audience membership
    genuinely churns instead of self-renewing forever:

      burst_browser    one or two 2-4 week browsing bursts, rare purchase
      new_entrant      starts browsing part-way through, later goes quiet
      churner          browses early, then goes quiet
      seasonal_buyer   buys every few weeks, but only within a season
      occasional_buyer buys once or twice, browses lightly
      dormant          barely active; one old purchase

    Returns (profiles, events, meta). Each event carries `available_at`
    (when the platform actually sees it): most arrive same-day, some are
    1-3 days late — ingestion delay is part of the staleness story.
    Planted truth at a day = the audience definitions applied to the
    COMPLETE planted event history up to that day (see run_benchmark);
    the system under test only sees events that have arrived."""
    rng = random.Random(seed)
    profiles, events = [], []
    archetypes = (["burst_browser"] * 30 + ["new_entrant"] * 15
                  + ["churner"] * 15 + ["seasonal_buyer"] * 18
                  + ["occasional_buyer"] * 12 + ["dormant"] * 10)
    for i in range(n_people):
        pid = f"P-{i:04d}"
        archetype = rng.choice(archetypes)
        tier = rng.choices(["gold", "silver", "bronze"], weights=[2, 3, 5])[0]
        lifetime = {"gold": rng.choice([1200, 1800, 2500]),
                    "silver": rng.choice([400, 800, 1100]),
                    "bronze": rng.choice([50, 200, 600])}[tier]
        profiles.append({"profile_id": pid, "attributes": {
            "tier": tier, "lifetime_value": lifetime,
            "city": rng.choice(["Baltimore", "Austin", "Denver", "Chicago"]),
            "archetype": archetype}})

        switch_day = rng.randint(5, 75)          # entrants start / churners stop
        active_until = switch_day + rng.randint(30, 70)
        burst_start = rng.randint(-80, 70)
        burst_end = burst_start + rng.randint(14, 30)
        second_burst = None
        if rng.random() < 0.4:
            second_start = burst_end + rng.randint(40, 80)
            second_burst = (second_start, second_start + rng.randint(14, 21))
        season_start = rng.randint(-70, 20)
        season_end = season_start + rng.randint(50, 90)
        next_purchase = season_start + rng.randint(0, 15)
        dormant_purchase_day = rng.randint(-85, -40)
        for day in range(start_day, end_day + 1):
            if archetype == "burst_browser":
                in_burst = (burst_start <= day <= burst_end or
                            (second_burst and second_burst[0] <= day <= second_burst[1]))
                p_view, p_cart, p_buy = (0.55, 0.05, 0.004) if in_burst else (0.02, 0.0, 0.0)
            elif archetype == "new_entrant":
                active = switch_day <= day <= active_until
                p_view, p_cart, p_buy = (0.50, 0.05, 0.010) if active else (0.02, 0.0, 0.0)
            elif archetype == "churner":
                active = day < switch_day
                p_view, p_cart, p_buy = (0.50, 0.05, 0.008) if active else (0.02, 0.0, 0.0)
            elif archetype == "seasonal_buyer":
                in_season = season_start <= day <= season_end
                p_view, p_cart, p_buy = (0.25, 0.10, 0.0) if in_season else (0.03, 0.0, 0.0)
            elif archetype == "occasional_buyer":
                p_view, p_cart, p_buy = 0.12, 0.04, 0.010
            else:  # dormant
                p_view, p_cart, p_buy = 0.03, 0.0, 0.0

            todays = []
            if rng.random() < p_view:
                todays.append("page_view")
            if rng.random() < p_cart:
                todays.append("cart_add")
            if rng.random() < p_buy:
                todays.append("purchase")
            if (archetype == "seasonal_buyer"
                    and season_start <= day <= season_end
                    and day >= next_purchase):
                todays.append("purchase")
                next_purchase = day + rng.randint(18, 35)
            if archetype == "dormant" and day == dormant_purchase_day:
                todays.append("purchase")

            for j, event_type in enumerate(todays):
                delay = rng.choices([0, 1, 2, 3], weights=[80, 10, 5, 5])[0]
                ts = BASE_TIME + day * DAY
                events.append({
                    "event_id": f"e{i}-{day}-{j}",
                    "profile_id": pid,
                    "event_type": event_type,
                    "timestamp": ts,
                    "available_at": ts + delay * DAY,
                    "properties": {},
                })
    events.sort(key=lambda e: (e["timestamp"], e["event_id"]))
    meta = {"seed": seed, "n_people": n_people,
            "start_day": start_day, "end_day": end_day}
    return profiles, events, meta


# ---------------------------------------------------------------------------
# Benchmark: dynamic (streaming/batch) vs frozen static list
# ---------------------------------------------------------------------------

EVAL_DAYS = [0, 7, 14, 30, 60, 90]


def run_benchmark(seed=42, n_people=500) -> dict:
    profiles, events, meta = generate_synthetic(seed=seed, n_people=n_people)
    audiences = AUDIENCES

    # Planted truth per day: definitions over the complete event history.
    # (Dynamic evaluation seeing the same complete history would score
    # 1.0 by construction — the measured quantities are how fast the
    # frozen list decays, and how much late-arriving events cost the
    # dynamic system. The README says this out loud.)
    truth_contexts, _ = build_contexts(profiles, events)
    truth_by_day = {
        day: evaluate_contexts(truth_contexts, audiences, BASE_TIME + day * DAY)
        for day in range(0, 91)
    }

    # Dynamic system: only events that have ARRIVED by each day. Contexts
    # are built incrementally as events arrive, evaluated daily.
    arrived_contexts, _ = build_contexts(profiles, [])
    by_arrival_all = sorted(events,
                             key=lambda e: (e["available_at"], e["event_id"]))
    arrived_by_day, cursor = {}, 0
    for day in range(0, 91):
        while (cursor < len(by_arrival_all)
               and by_arrival_all[cursor]["available_at"] <= BASE_TIME + day * DAY):
            ev = by_arrival_all[cursor]
            if ev["profile_id"] in arrived_contexts:
                arrived_contexts[ev["profile_id"]].add_event(ev)
            cursor += 1
        arrived_by_day[day] = evaluate_contexts(
            arrived_contexts, audiences, BASE_TIME + day * DAY)
    dynamic_by_day = {day: arrived_by_day[day] for day in EVAL_DAYS}
    streaming_by_day = {}

    # Streaming replay: events fed in arrival order, ticked daily so
    # lookback expiries eject members. Must agree with batch at eval days.
    engine = StreamingAudienceEngine(profiles, audiences)
    by_arrival = sorted(events, key=lambda e: (e["available_at"], e["event_id"]))
    cursor = 0
    for day in range(meta["start_day"], 91):
        day_start = BASE_TIME + day * DAY
        while cursor < len(by_arrival) and by_arrival[cursor]["available_at"] <= day_start:
            ev = by_arrival[cursor]
            engine.process_event(ev, arrived_at=ev["available_at"])
            cursor += 1
        engine.tick(day_start)
        if day in EVAL_DAYS:
            streaming_by_day[day] = {name: set(ids)
                                     for name, ids in engine.membership.items()}
    streaming_matches_batch = all(
        streaming_by_day[day] == dynamic_by_day[day] for day in EVAL_DAYS)
    enters = sum(1 for ts, _, _, a in engine.history
                 if a == "entered" and ts >= BASE_TIME)
    exits = sum(1 for ts, _, _, a in engine.history
                if a == "exited" and ts >= BASE_TIME)

    # Frozen static list: built from arrived data on day 0, never refreshed.
    frozen = dynamic_by_day[0]
    decay = decay_curve(frozen, {d: truth_by_day[d] for d in EVAL_DAYS})
    # Half-life from the DAILY decay curve, not the sparse eval points.
    daily_decay = decay_curve(frozen, truth_by_day)
    half_lives = {name: audience_half_life(rows)
                  for name, rows in daily_decay.items()}

    # Micro-averaged dynamic vs static at each eval day.
    timeline = []
    for day in EVAL_DAYS:
        row = {"day": day}
        for label, predicted_by_aud in (("dynamic", dynamic_by_day[day]),
                                        ("static", frozen)):
            pred_all, truth_all = set(), set()
            for name in frozen:
                pred_all |= {(name, pid) for pid in predicted_by_aud[name]}
                truth_all |= {(name, pid) for pid in truth_by_day[day][name]}
            scores = _precision_recall_f1(pred_all, truth_all)
            row[label] = scores
        # Missed NEW qualifiers: truth members who were not in day-0 truth
        # and whom the frozen list therefore cannot contain.
        new_qualifiers = sum(
            len(truth_by_day[day][name] - truth_by_day[0][name])
            for name in frozen)
        row["static"]["missed_new_qualifiers"] = new_qualifiers
        timeline.append(row)

    cadences = [simulate_refresh_cadence(truth_by_day, cadence,
                                         snapshot_by_day=arrived_by_day)
                for cadence in (1, 7, 14, 30, None)]

    arrived_day0 = [e for e in events if e["available_at"] <= BASE_TIME]
    edge = {aud.name: boundary_sensitivity(profiles, arrived_day0, aud, BASE_TIME)
            for aud in audiences}
    size_estimate = {
        aud.name: estimate_audience_size(profiles, arrived_day0, aud, BASE_TIME,
                                         sample_fraction=0.1, seed=seed)
        for aud in audiences}
    actual_day0 = {name: len(truth_by_day[0][name]) for name in frozen}

    return {
        "seed": seed, "people": n_people, "events": len(events),
        "late_events": sum(1 for e in events if e["available_at"] > e["timestamp"]),
        "eval_days": EVAL_DAYS,
        "timeline": timeline,
        "decay": decay,
        "half_lives_days": half_lives,
        "cadences": cadences,
        "boundary_sensitivity_day0": edge,
        "size_estimate_day0": size_estimate,
        "actual_size_day0": actual_day0,
        "streaming_matches_batch": streaming_matches_batch,
        "streaming_enters_after_day0": enters,
        "streaming_exits_after_day0": exits,
        "streaming_orphan_events": engine.orphan_events,
    }


def print_benchmark(result: dict) -> None:
    print("audience-half-life — seeded staleness benchmark")
    print(f"  seed={result['seed']}  people={result['people']}  "
          f"events={result['events']}  late-arriving={result['late_events']}")
    print("  Dynamic = re-evaluated on arrived events; "
          "Static = list frozen at day 0, never refreshed.")
    print(f"  {'day':>4}  {'dyn P/R/F1':>22}  {'static P/R/F1':>22}  "
          f"{'ghosts':>7}  {'missed-new':>10}")
    for row in result["timeline"]:
        d, s = row["dynamic"], row["static"]
        print(f"  {row['day']:>4}  "
              f"{d['precision']:.3f}/{d['recall']:.3f}/{d['f1']:.3f}      "
              f"{s['precision']:.3f}/{s['recall']:.3f}/{s['f1']:.3f}      "
              f"{s['ghost_members']:>7}  {s['missed_new_qualifiers']:>10}")
    print("  Audience half-life (days until half the day-0 members "
          "no longer qualify):")
    for name, half_life in result["half_lives_days"].items():
        label = f"{half_life:g} days" if half_life is not None else ">90 days"
        print(f"    {name:<26} {label}")
    print("  Refresh cadence vs wrong targeting over 90 days "
          "(ghost + missed member-days):")
    for cadence in result["cadences"]:
        label = ("never (static)" if cadence["cadence_days"] is None
                 else f"every {cadence['cadence_days']}d")
        print(f"    {label:<16} refreshes={cadence['refreshes']:>3}  "
              f"ghost-days={cadence['ghost_member_days']:>6}  "
              f"missed-days={cadence['missed_member_days']:>6}  "
              f"error-days={cadence['error_member_days']:>6}")
    print("  Lookback-edge sensitivity at day 0 "
          "(membership swing if windows shift by 1 day):")
    for name, edge in result["boundary_sensitivity_day0"].items():
        print(f"    {name:<26} members={edge['members']:>4}  "
              f"+{edge['gained_if_window_wider']} if wider / "
              f"-{edge['lost_if_window_narrower']} if narrower  "
              f"(swing {edge['edge_swing_pct']}%)")
    print("  Audience size estimate at day 0 (10% sample) vs actual:")
    for name, est in result["size_estimate_day0"].items():
        print(f"    {name:<26} estimated {est['estimated_size']:g} "
              f"(95% CI {est['ci95_low']:g}-{est['ci95_high']:g}), "
              f"actual {result['actual_size_day0'][name]}")
    print(f"  streaming replay matches batch at every eval day: "
          f"{result['streaming_matches_batch']}  "
          f"(enters after day 0: {result['streaming_enters_after_day0']}, "
          f"exits: {result['streaming_exits_after_day0']})")


# ---------------------------------------------------------------------------
# Demo + CLI
# ---------------------------------------------------------------------------

def demo() -> None:
    now = BASE_TIME
    profiles = [
        {"profile_id": "ana", "attributes": {"tier": "gold", "lifetime_value": 1400}},
        {"profile_id": "ben", "attributes": {"tier": "silver", "lifetime_value": 800}},
        {"profile_id": "cy", "attributes": {"tier": "bronze", "lifetime_value": 200}},
        {"profile_id": "dee", "attributes": {"tier": "gold", "lifetime_value": 1800}},
    ]

    def ev(eid, pid, etype, days_ago):
        return {"event_id": eid, "profile_id": pid, "event_type": etype,
                "timestamp": now - days_ago * DAY, "properties": {}}

    events = [
        ev("e1", "ana", "purchase", 5),                       # recent purchaser
        ev("e2", "ben", "page_view", 1), ev("e3", "ben", "page_view", 3),
        ev("e4", "ben", "page_view", 6),                      # engaged, no purchase
        ev("e5", "cy", "purchase", 45),                       # aged out of 30d window
        ev("e6", "dee", "purchase", 60),                      # winback band (31-90d)
    ]
    print("Audience definitions:")
    for aud in AUDIENCES:
        print(f"  {aud.name}: {aud.condition.describe()}")
    members = evaluate_batch(profiles, events, AUDIENCES, now)
    print("\nBatch membership at day 0:")
    for name, ids in members.items():
        print(f"  {name}: {sorted(ids)}")
    print("\nWhy is cy not a recent purchaser?")
    print(" ", json.dumps(explain_membership(
        AUDIENCES_BY_NAME["recent_purchasers"], profiles[2],
        [e for e in events if e["profile_id"] == "cy"], now)["explanation"]))
    print("\nStreaming: ben buys -> leaves engaged_non_purchasers, "
          "enters recent_purchasers")
    engine = StreamingAudienceEngine(profiles, AUDIENCES)
    for event in sorted(events, key=lambda e: e["timestamp"]):
        engine.process_event(event)
    engine.tick(now)
    print(" ", engine.process_event(ev("e7", "ben", "purchase", 0)))
    print("\nTick 31 days with no new events — windows expire, ghosts leave:")
    for change in engine.tick(now + 31 * DAY):
        print(" ", change)
    print("\nSize estimate for recent_purchasers (50% sample):",
          estimate_audience_size(profiles, events,
                                 AUDIENCES_BY_NAME["recent_purchasers"], now,
                                 sample_fraction=0.5))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="small walkthrough")
    parser.add_argument("--benchmark", action="store_true",
                        help="seeded staleness benchmark vs frozen static list")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--people", type=int, default=500)
    parser.add_argument("--file", help="JSON {profiles, events, audiences?, now?}")
    args = parser.parse_args(argv)
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            data = json.load(fh)
        audiences = ([AudienceDefinition.from_dict(a) for a in data["audiences"]]
                     if data.get("audiences") else AUDIENCES)
        now = data.get("now", max([e["timestamp"] for e in data.get("events", [])],
                                  default=BASE_TIME))
        contexts, orphans = build_contexts(data["profiles"], data.get("events", []))
        members = evaluate_contexts(contexts, audiences, now)
        print(f"profiles: {len(contexts)}  orphan events: {len(orphans)}  now: {now}")
        for aud in audiences:
            print(f"audience {aud.name} ({aud.condition.describe()}): "
                  f"{len(members[aud.name])} {sorted(members[aud.name])}")
        print("overlap:", json.dumps(audience_overlap(members)))
        return 0
    if args.benchmark:
        print_benchmark(run_benchmark(seed=args.seed, n_people=args.people))
        return 0
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
