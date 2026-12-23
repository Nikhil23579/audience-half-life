#!/usr/bin/env python3
"""Tests for audience_half_life.py — stdlib unittest, no dependencies.

Run:  python3 -m unittest test_audience_half_life -v
"""
import unittest

from audience_half_life import (
    AUDIENCES, AUDIENCES_BY_NAME, BASE_TIME, DAY, And, AttributeCondition,
    AudienceDefinition, EventCondition, Not, Or, RecencyCondition,
    SchemaError, StreamingAudienceEngine, audience_half_life,
    audience_overlap, boundary_sensitivity, condition_from_dict,
    decay_curve, diff_membership, estimate_audience_size, evaluate_batch,
    evaluate_condition, explain_membership, generate_synthetic,
    run_benchmark, simulate_refresh_cadence, track_membership_over_time,
    validate_event, validate_profile,
)

NOW = BASE_TIME


def profile(pid="p1", **attrs):
    base = {"tier": "gold", "lifetime_value": 1400, "city": "Baltimore"}
    base.update(attrs)
    return {"profile_id": pid, "attributes": base}


def event(eid, pid="p1", etype="page_view", days_ago=0):
    return {"event_id": eid, "profile_id": pid, "event_type": etype,
            "timestamp": NOW - days_ago * DAY, "properties": {}}


class ValidationTests(unittest.TestCase):
    def test_valid_profile_and_event_pass(self):
        self.assertEqual(validate_profile(profile())["profile_id"], "p1")
        self.assertEqual(validate_event(event("e1"))["event_type"], "page_view")

    def test_profile_missing_fields_rejected(self):
        with self.assertRaises(SchemaError):
            validate_profile({"profile_id": "p1"})

    def test_unknown_event_type_rejected(self):
        with self.assertRaises(SchemaError):
            validate_event(event("e1", etype="teleport"))

    def test_bad_condition_definitions_rejected(self):
        with self.assertRaises(SchemaError):
            AttributeCondition("tier", "contains", "gold")
        with self.assertRaises(SchemaError):
            EventCondition("purchase", lookback_days=-1)
        with self.assertRaises(SchemaError):
            EventCondition("purchase", 30, min_count=3, max_count=1)
        with self.assertRaises(SchemaError):
            condition_from_dict({"type": "sql", "query": "select 1"})


class ConditionTests(unittest.TestCase):
    def test_attribute_operators(self):
        p = profile()
        cases = [
            (AttributeCondition("tier", "eq", "gold"), True),
            (AttributeCondition("tier", "ne", "gold"), False),
            (AttributeCondition("lifetime_value", "gte", 1000), True),
            (AttributeCondition("lifetime_value", "lt", 1000), False),
            (AttributeCondition("tier", "in", ["gold", "silver"]), True),
            (AttributeCondition("tier", "not_in", ["gold"]), False),
            (AttributeCondition("city", "exists"), True),
            (AttributeCondition("email", "not_exists"), True),
            (AttributeCondition("email", "eq", "a@example.com"), False),
            # type mismatch never satisfies a comparison, never crashes
            (AttributeCondition("tier", "gt", 5), False),
        ]
        for cond, expected in cases:
            self.assertEqual(evaluate_condition(cond, p, [], NOW), expected,
                             cond.describe())

    def test_lookback_window_boundary_is_inclusive(self):
        cond = EventCondition("purchase", lookback_days=30)
        self.assertTrue(evaluate_condition(
            cond, profile(), [event("e1", etype="purchase", days_ago=30)], NOW))
        self.assertFalse(evaluate_condition(
            cond, profile(), [event("e1", etype="purchase", days_ago=31)], NOW))

    def test_future_events_never_count(self):
        cond = EventCondition("purchase", lookback_days=30)
        future = event("e1", etype="purchase", days_ago=-5)
        self.assertFalse(evaluate_condition(cond, profile(), [future], NOW))

    def test_frequency_condition(self):
        cond = EventCondition("page_view", lookback_days=7, min_count=3)
        two = [event("e1", days_ago=1), event("e2", days_ago=2)]
        three = two + [event("e3", days_ago=7)]
        stale_third = two + [event("e3", days_ago=8)]
        self.assertFalse(evaluate_condition(cond, profile(), two, NOW))
        self.assertTrue(evaluate_condition(cond, profile(), three, NOW))
        self.assertFalse(evaluate_condition(cond, profile(), stale_third, NOW))

    def test_no_purchase_in_90d_two_ways(self):
        absence = EventCondition("purchase", 90, min_count=0, max_count=0)
        negated = Not(EventCondition("purchase", 90))
        old = [event("e1", etype="purchase", days_ago=120)]
        recent = [event("e1", etype="purchase", days_ago=10)]
        for cond in (absence, negated):
            self.assertTrue(evaluate_condition(cond, profile(), [], NOW))
            self.assertTrue(evaluate_condition(cond, profile(), old, NOW))
            self.assertFalse(evaluate_condition(cond, profile(), recent, NOW))

    def test_recency_band(self):
        cond = RecencyCondition("purchase", min_days_ago=31, max_days_ago=90)
        self.assertFalse(evaluate_condition(cond, profile(), [], NOW))
        self.assertFalse(evaluate_condition(
            cond, profile(), [event("e1", etype="purchase", days_ago=5)], NOW))
        self.assertTrue(evaluate_condition(
            cond, profile(), [event("e1", etype="purchase", days_ago=60)], NOW))
        self.assertFalse(evaluate_condition(
            cond, profile(), [event("e1", etype="purchase", days_ago=120)], NOW))

    def test_and_or_not_composition(self):
        cond = And([
            AttributeCondition("tier", "in", ["gold", "silver"]),
            Or([EventCondition("purchase", 30),
                EventCondition("cart_add", 14, min_count=2)]),
            Not(EventCondition("cart_abandon", 7)),
        ])
        bought = [event("e1", etype="purchase", days_ago=3)]
        self.assertTrue(evaluate_condition(cond, profile(), bought, NOW))
        self.assertFalse(evaluate_condition(
            cond, profile(tier="bronze"), bought, NOW))
        abandoned = bought + [event("e2", etype="cart_abandon", days_ago=1)]
        self.assertFalse(evaluate_condition(cond, profile(), abandoned, NOW))

    def test_definition_json_round_trip(self):
        for aud in AUDIENCES:
            restored = AudienceDefinition.from_dict(aud.to_dict())
            self.assertEqual(restored.condition.describe(),
                             aud.condition.describe())
            self.assertEqual(restored.to_dict(), aud.to_dict())

    def test_duplicate_event_ids_count_once(self):
        cond = EventCondition("page_view", lookback_days=7, min_count=3)
        replayed = [event("e1", days_ago=1)] * 3  # same event, replayed
        self.assertFalse(evaluate_condition(cond, profile(), replayed, NOW))

    def test_explain_shows_why_not_member(self):
        aud = AUDIENCES_BY_NAME["engaged_non_purchasers"]
        events = [event("e1", days_ago=1), event("e2", days_ago=2),
                  event("e3", days_ago=3),
                  event("e4", etype="purchase", days_ago=10)]
        result = explain_membership(aud, profile(), events, NOW)
        self.assertFalse(result["member"])
        child_results = [c["result"]
                         for c in result["explanation"]["children"]]
        self.assertEqual(child_results, [True, False])  # engaged, but bought


class BatchAndStreamingTests(unittest.TestCase):
    def setUp(self):
        self.profiles = [profile("ana"), profile("ben", tier="silver",
                                                 lifetime_value=800),
                         profile("cy", tier="bronze", lifetime_value=200)]
        self.events = [
            event("e1", "ana", "purchase", days_ago=5),
            event("e2", "ben", "page_view", days_ago=1),
            event("e3", "ben", "page_view", days_ago=3),
            event("e4", "ben", "page_view", days_ago=6),
            event("e5", "cy", "purchase", days_ago=45),
            event("e6", "ghost", "purchase", days_ago=1),  # orphan profile
        ]

    def test_batch_evaluation(self):
        members = evaluate_batch(self.profiles, self.events, AUDIENCES, NOW)
        self.assertEqual(members["recent_purchasers"], {"ana"})
        self.assertEqual(members["engaged_non_purchasers"], {"ben"})
        self.assertEqual(members["high_value_active"], {"ana"})
        self.assertEqual(members["winback_lapsed"], set())  # cy is bronze

    def test_diff_membership_enter_exit(self):
        before = {"a": {"p1", "p2"}}
        after = {"a": {"p2", "p3"}}
        diff = diff_membership(before, after)["a"]
        self.assertEqual(diff["entered"], {"p3"})
        self.assertEqual(diff["exited"], {"p1"})
        self.assertEqual(diff["retained"], {"p2"})

    def test_track_membership_over_time(self):
        snapshots, transitions = track_membership_over_time(
            self.profiles, self.events, AUDIENCES,
            [NOW, NOW + 31 * DAY])
        self.assertEqual(snapshots[0][1]["recent_purchasers"], {"ana"})
        self.assertEqual(snapshots[1][1]["recent_purchasers"], set())
        exited = transitions[0][1]["recent_purchasers"]["exited"]
        self.assertEqual(exited, {"ana"})

    def test_streaming_enter_on_event_exit_on_purchase(self):
        engine = StreamingAudienceEngine(self.profiles, AUDIENCES)
        for ev in sorted(self.events, key=lambda e: e["timestamp"]):
            engine.process_event(ev)
        engine.tick(NOW)
        self.assertEqual(engine.membership["engaged_non_purchasers"], {"ben"})
        changes = engine.process_event(event("e7", "ben", "purchase", days_ago=0))
        self.assertIn(("engaged_non_purchasers", "ben", "exited"), changes)
        self.assertIn(("recent_purchasers", "ben", "entered"), changes)
        self.assertEqual(engine.orphan_events, 1)

    def test_streaming_tick_expires_windows_without_events(self):
        engine = StreamingAudienceEngine(self.profiles, AUDIENCES)
        for ev in sorted(self.events, key=lambda e: e["timestamp"]):
            engine.process_event(ev)
        engine.tick(NOW)
        changes = engine.tick(NOW + 31 * DAY)  # silence; windows age out
        self.assertIn(("recent_purchasers", "ana", "exited"), changes)
        self.assertEqual(engine.membership["recent_purchasers"], set())

    def test_streaming_attribute_update_moves_membership(self):
        profiles = [profile("dee", tier="bronze", lifetime_value=200)]
        events = [event("e1", "dee", "purchase", days_ago=60)]
        engine = StreamingAudienceEngine(profiles, AUDIENCES)
        engine.process_event(events[0])
        engine.tick(NOW)
        self.assertEqual(engine.membership["winback_lapsed"], set())
        changes = engine.update_attributes("dee", {"tier": "gold"}, NOW)
        self.assertIn(("winback_lapsed", "dee", "entered"), changes)

    def test_streaming_duplicate_and_late_events(self):
        engine = StreamingAudienceEngine([profile("ana")], AUDIENCES)
        ev = event("e1", "ana", "purchase", days_ago=10)
        engine.process_event(ev, arrived_at=NOW)  # 10 days late
        self.assertEqual(engine.membership["recent_purchasers"], {"ana"})
        self.assertEqual(engine.process_event(ev, arrived_at=NOW), [])
        self.assertEqual(engine.duplicate_events, 1)
        with self.assertRaises(ValueError):
            engine.tick(NOW - DAY)  # clock never rewinds

    def test_streaming_matches_batch_on_synthetic_timeline(self):
        profiles, events, _ = generate_synthetic(seed=7, n_people=80)
        engine = StreamingAudienceEngine(profiles, AUDIENCES)
        by_arrival = sorted(events,
                            key=lambda e: (e["available_at"], e["event_id"]))
        cursor = 0
        for day in range(-90, 31):
            day_start = BASE_TIME + day * DAY
            while (cursor < len(by_arrival)
                   and by_arrival[cursor]["available_at"] <= day_start):
                ev = by_arrival[cursor]
                engine.process_event(ev, arrived_at=ev["available_at"])
                cursor += 1
            engine.tick(day_start)
        arrived = [e for e in events if e["available_at"] <= BASE_TIME + 30 * DAY]
        batch = evaluate_batch(profiles, arrived, AUDIENCES,
                               BASE_TIME + 30 * DAY)
        self.assertEqual(engine.membership, batch)


class EstimationAndStalenessTests(unittest.TestCase):
    def test_size_estimate_full_sample_is_exact(self):
        profiles = [profile(f"p{i}") for i in range(10)]
        events = [event(f"e{i}", f"p{i}", "purchase", days_ago=1)
                  for i in range(4)]
        est = estimate_audience_size(
            profiles, events, AUDIENCES_BY_NAME["recent_purchasers"], NOW,
            sample_fraction=1.0)
        self.assertEqual(est["estimated_size"], 4.0)
        self.assertEqual(est["ci95_low"], est["ci95_high"])

    def test_size_estimate_is_deterministic_and_interval_covers(self):
        profiles, events, _ = generate_synthetic(seed=42, n_people=500)
        arrived = [e for e in events if e["available_at"] <= BASE_TIME]
        aud = AUDIENCES_BY_NAME["recent_purchasers"]
        a = estimate_audience_size(profiles, arrived, aud, BASE_TIME,
                                   sample_fraction=0.1, seed=42)
        b = estimate_audience_size(profiles, arrived, aud, BASE_TIME,
                                   sample_fraction=0.1, seed=42)
        self.assertEqual(a, b)
        actual = len(evaluate_batch(profiles, arrived, [aud],
                                    BASE_TIME)["recent_purchasers"])
        self.assertLessEqual(a["ci95_low"], actual)
        self.assertLessEqual(actual, a["ci95_high"])

    def test_audience_overlap(self):
        overlap = audience_overlap({"a": {"p1", "p2"}, "b": {"p2", "p3"}})
        self.assertEqual(overlap["a ∩ b"]["overlap"], 1)
        self.assertAlmostEqual(overlap["a ∩ b"]["jaccard"], 1 / 3, places=3)

    def test_decay_curve_counts_ghosts_and_missed(self):
        frozen = {"aud": {"p1", "p2", "p3"}}
        truth = {0: {"aud": {"p1", "p2", "p3"}},
                 30: {"aud": {"p2", "p4"}}}
        rows = decay_curve(frozen, truth)["aud"]
        self.assertEqual(rows[0]["f1"], 1.0)
        self.assertEqual(rows[1]["ghost_members"], 2)       # p1, p3 aged out
        self.assertEqual(rows[1]["missed_qualifiers"], 1)   # p4 newly qualifies
        self.assertAlmostEqual(rows[1]["retention"], 1 / 3, places=3)

    def test_half_life_interpolation_and_never(self):
        rows = [{"day": 0, "retention": 1.0}, {"day": 10, "retention": 0.6},
                {"day": 20, "retention": 0.4}]
        self.assertEqual(audience_half_life(rows), 15.0)
        self.assertIsNone(audience_half_life(
            [{"day": 0, "retention": 1.0}, {"day": 90, "retention": 0.8}]))

    def test_boundary_sensitivity(self):
        profiles = [profile(f"p{i}") for i in range(3)]
        events = [event("e0", "p0", "purchase", days_ago=30),   # on the edge
                  event("e1", "p1", "purchase", days_ago=31),   # just outside
                  event("e2", "p2", "purchase", days_ago=5)]
        edge = boundary_sensitivity(
            profiles, events, AUDIENCES_BY_NAME["recent_purchasers"], NOW)
        self.assertEqual(edge["members"], 2)
        self.assertEqual(edge["gained_if_window_wider"], 1)
        self.assertEqual(edge["lost_if_window_narrower"], 1)
        self.assertEqual(edge["edge_swing_pct"], 100.0)

    def test_refresh_cadence_tradeoff(self):
        truth = {day: {"aud": {f"p{day}"}} for day in range(0, 91)}
        daily = simulate_refresh_cadence(truth, 1)
        weekly = simulate_refresh_cadence(truth, 7)
        never = simulate_refresh_cadence(truth, None)
        self.assertEqual(daily["error_member_days"], 0)
        self.assertLess(weekly["error_member_days"],
                        never["error_member_days"])
        self.assertEqual(never["refreshes"], 1)
        self.assertGreater(daily["refreshes"], weekly["refreshes"])


class BenchmarkTests(unittest.TestCase):
    def test_synthetic_data_is_seeded_and_reproducible(self):
        a = generate_synthetic(seed=7, n_people=50)
        b = generate_synthetic(seed=7, n_people=50)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])

    def test_benchmark_static_list_rots_dynamic_does_not(self):
        result = run_benchmark(seed=42, n_people=500)
        day0, day90 = result["timeline"][0], result["timeline"][-1]
        self.assertEqual(day90["day"], 90)
        # Frozen list decays hard; dynamic stays near truth (only
        # late-arriving events cost it anything).
        self.assertLess(day90["static"]["f1"], day0["static"]["f1"] - 0.3)
        self.assertGreater(day90["dynamic"]["f1"], 0.95)
        self.assertGreater(day90["static"]["ghost_members"], 0)
        self.assertGreater(day90["static"]["missed_new_qualifiers"], 0)
        self.assertTrue(result["streaming_matches_batch"])
        # Short-window audiences rot faster than long-window ones.
        half = result["half_lives_days"]
        self.assertIsNotNone(half["engaged_non_purchasers"])
        self.assertLess(half["engaged_non_purchasers"],
                        half["recent_purchasers"])
        # Cadence: never refreshing is the most wrong targeting.
        errors = [c["error_member_days"] for c in result["cadences"]]
        self.assertEqual(errors, sorted(errors))

    def test_benchmark_reproducible(self):
        a = run_benchmark(seed=3, n_people=120)
        b = run_benchmark(seed=3, n_people=120)
        self.assertEqual(a["timeline"], b["timeline"])
        self.assertEqual(a["half_lives_days"], b["half_lives_days"])


if __name__ == "__main__":
    unittest.main()
