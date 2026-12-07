import unittest
from datetime import date

from model import features, models
from model.backtest import mean_distance, metrics
from model.data import borrow_downloads

PRED = date(2026, 7, 1)


def record(purl, published, **extra):
    row = {"purl": purl, "package_created_at": "2020-01-01T00:00:00.000Z",
           "published_at": published, "dependency_count": 1}
    for sev in features.SEVERITIES + ["unknown"]:
        row[f"ghsa_{sev}_count"] = 0
        row[f"target_ghsa_{sev}_count_90d"] = 0
        for i in range(12):
            row[f"ghsa_{sev}_count_M{i}"] = 0
    row.update(extra)
    return row


class FeatureTests(unittest.TestCase):
    def test_split_purl(self):
        self.assertEqual(features.split_purl("pkg:npm/%40babel/core@7.0.0"), ("@babel/core", "7.0.0"))
        self.assertEqual(features.split_purl("pkg:npm/minimist@1.2.8"), ("minimist", "1.2.8"))
        self.assertEqual(features.split_purl("PKG:NPM/minimist@1.2.8?repository_url=x#lib"),
                         ("minimist", "1.2.8"))

    def test_version_key(self):
        key = features.version_key
        self.assertEqual(key("1.2.3"), (1, 2, 3, 1))
        self.assertEqual(key("v1.2.3"), (1, 2, 3, 1))
        self.assertEqual(key("1.2.3+build.5"), (1, 2, 3, 1))
        self.assertLess(key("1.2.3-beta.1"), key("1.2.3"))
        self.assertLess(key("1.2.3"), key("1.10.0"))
        with self.assertRaises(ValueError):
            key("latest")

    def test_odd_versions_stay_one_package(self):
        records = [record("pkg:npm/a@2.0.0-rc.1", "2026-05-01T00:00:00.000Z", dependency_count=7),
                   record("pkg:npm/a@1.9.0", "2026-01-01T00:00:00.000Z", dependency_count=3),
                   record("pkg:npm/a@v1.9.1", "2026-02-01T00:00:00.000Z", dependency_count=4)]
        self.assertEqual(list(features.group_by_package(records)), ["a"])
        f = features.package_features(records, PRED)
        self.assertEqual((f["dependency_count"], f["latest_major"]), (7, 2))
        records.append(record("pkg:npm/a@not-a-version", "2026-06-01T00:00:00.000Z",
                              dependency_count=9))
        self.assertEqual(list(features.group_by_package(records)), ["a"])
        f = features.package_features(records, PRED)  # unreadable version: newest release
        self.assertEqual((f["dependency_count"], f["latest_major"]), (9, None))

    def test_non_finite_cells_count_as_missing(self):
        clean = record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z", ghsa_high_count=3,
                       ghsa_high_count_M1=1, ghsa_high_count_M2="", dependency_count="")
        odd = dict(clean, ghsa_high_count_M2="nan", dependency_count="inf")
        self.assertEqual(features.package_features([odd], PRED),
                         features.package_features([clean], PRED))

    def test_static_columns_come_from_the_latest_version(self):
        records = [
            record("pkg:npm/a@2.0.0", "2026-01-01T00:00:00.000Z", dependency_count=5),
            record("pkg:npm/a@1.9.9", "2026-06-01T00:00:00.000Z", dependency_count=9),
            record("pkg:npm/a@1.10.0", "2026-03-01T00:00:00.000Z", dependency_count=7),
        ]
        f = features.package_features(records, PRED)
        self.assertEqual(f["dependency_count"], 5)  # highest semantic version, not the newest
        self.assertEqual(f["latest_major"], 2)
        no_purl = [dict(r, purl="") for r in records]
        f = features.package_features(no_purl, PRED)
        self.assertEqual(f["dependency_count"], 9)  # without versions: the newest release
        self.assertIsNone(f["latest_major"])
        self.assertEqual(f["versions_in_window"], 3)
        self.assertEqual(f["days_since_last_release"], 30)

    def test_ghsa_windows_and_csv_strings(self):
        r = record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z",
                   ghsa_high_count="7", ghsa_high_count_M0="1", ghsa_high_count_M2="2",
                   ghsa_high_count_M11="1", ghsa_low_count=1, package_downloads_M0="",
                   target_ghsa_high_count_90d="3")
        f = features.package_features([r], PRED)
        self.assertEqual((f["ghsa_high_3m"], f["ghsa_high_12m"], f["ghsa_high_older"]), (3, 4, 3))
        self.assertEqual((f["ghsa_total"], f["ghsa_12m"]), (8, 4))
        self.assertIsNone(f["downloads_1m"])
        self.assertEqual(features.package_targets([r])["high"], 3)

    def test_ghsa_history_survives_per_version_counts(self):
        # Counted per version: the old version is affected, the latest one is fixed and shows 0.
        old = record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z",
                     ghsa_high_count=5, ghsa_high_count_M1=2, ghsa_low_count_M4=1, ghsa_low_count=1)
        fixed = record("pkg:npm/a@1.1.0", "2026-05-01T00:00:00.000Z",
                       ghsa_high_count=1, ghsa_high_count_M0=1)
        f = features.package_features([old, fixed], PRED)
        self.assertEqual((f["ghsa_high_total"], f["ghsa_high_3m"], f["ghsa_high_12m"]), (5, 3, 3))
        self.assertEqual((f["ghsa_low_total"], f["ghsa_low_12m"]), (1, 1))
        # Counted per package: every record is the same, so the result is that record's values.
        same = [record(f"pkg:npm/a@1.{i}.0", "2026-01-01T00:00:00.000Z",
                       ghsa_high_count=5, ghsa_high_count_M1=2) for i in range(3)]
        self.assertEqual(features.package_features(same, PRED)["ghsa_high_total"],
                         features.package_features(same[:1], PRED)["ghsa_high_total"])

    def test_github_features(self):
        empty = features.package_features([record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z")], PRED)
        self.assertIsNone(empty["gh_issues_opened_12m"])
        self.assertIsNone(empty["gh_issue_close_ratio"])
        filled = {f"{s}_M{i}": 0 for i in range(12) for s in (
            "issues_opened", "issues_closed", "pull_requests_opened", "pull_requests_merged",
            "pull_requests_closed_unmerged", "issues_open_at_month_end",
            "pull_requests_open_at_month_end")}
        filled.update(issues_opened_M0=3, issues_opened_M5="1", issues_closed_M1=2,
                      issues_open_at_month_end_M0=7, issues_open_at_month_end_M1=9,
                      pull_requests_merged_M11=4)
        f = features.package_features(
            [record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z", **filled)], PRED)
        self.assertEqual((f["gh_issues_opened_3m"], f["gh_issues_opened_12m"]), (3, 4))
        self.assertEqual((f["gh_issues_open"], f["gh_prs_open"], f["gh_prs_merged_12m"]), (7, 0, 4))
        self.assertEqual(f["gh_issue_close_ratio"], 0.5)
        self.assertTrue(all(k.startswith(features.GITHUB_PREFIX)
                            for k in features.github_features({})))

    def test_group_by_package(self):
        groups = features.group_by_package([{"purl": "pkg:npm/%40s/a@1.0.0"},
                                            {"purl": "pkg:npm/%40s/a@1.1.0"},
                                            {"purl": "pkg:npm/b@1.0.0"}])
        self.assertEqual({k: len(v) for k, v in groups.items()}, {"@s/a": 2, "b": 1})

    def test_records_without_purl(self):
        records = [
            record("", "2026-01-01T00:00:00.000Z", dependency_count=5),
            record("", "2026-06-01T00:00:00.000Z", dependency_count=9),
            record("", "2026-03-01T00:00:00.000Z", dependency_count=7),
        ]
        for r in records[1:]:
            del r["purl"]  # a missing column and an empty cell are treated alike
        groups = features.group_by_package(records)
        self.assertEqual([len(v) for v in groups.values()], [3])
        other = record("", "2026-02-01T00:00:00.000Z", package_created_at="2021-01-01T00:00:00.000Z")
        self.assertEqual(len(features.group_by_package(records + [other])), 2)
        f = features.package_features(records, PRED)
        self.assertEqual(f["dependency_count"], 9)  # the newest release is the latest version
        self.assertIsNone(f["latest_major"])
        self.assertEqual((f["versions_in_window"], f["days_since_last_release"]), (3, 30))

    def test_borrow_downloads_shifts_months(self):
        donor = record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z",
                       **{f"package_downloads_M{i}": 100 + i for i in range(12)})
        target = record("pkg:npm/a@0.9.0", "2026-01-01T00:00:00.000Z")
        other = record("pkg:npm/b@0.9.0", "2026-01-01T00:00:00.000Z")
        borrow_downloads([target, other], [donor], 3)
        self.assertEqual(target["package_downloads_M0"], 103)
        self.assertEqual(target["package_downloads_M8"], 111)
        self.assertIsNone(target["package_downloads_M9"])
        self.assertIsNone(other["package_downloads_M0"])


class ModelTests(unittest.TestCase):
    def test_naive_and_zero(self):
        r = record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z", ghsa_high_count=4,
                   ghsa_high_count_M5=4)
        f = features.package_features([r], PRED)
        self.assertAlmostEqual(models.predict_naive(f)["high"], 4 * 90 / 365)
        self.assertEqual(models.predict_naive(f)["low"], 0)
        self.assertEqual(set(models.predict_zero(f)), set(features.SEVERITIES))

    def test_poisson_prediction_from_coefficients(self):
        r = record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z")
        f = features.package_features([r], PRED)
        n = len(models.FEATURE_NAMES)
        model = {"kind": "poisson", "features": models.FEATURE_NAMES,
                 "coef": {sev: [-2.0] + [0.0] * n for sev in features.SEVERITIES}}
        pred = models.predict_poisson(model, f)
        self.assertAlmostEqual(pred["high"], 0.1353352832, places=6)
        self.assertEqual(len(models.feature_vector(f, "high")), n)

    def test_github_model_only_for_records_with_github_columns(self):
        from model.predict import predict_packages

        def constant(intercept):
            n = len(models.FEATURE_NAMES)
            return {"kind": "poisson", "features": models.FEATURE_NAMES,
                    "coef": {sev: [intercept] + [0.0] * n for sev in features.SEVERITIES}}

        groups = {
            "plain": [record("pkg:npm/plain@1.0.0", "2026-01-01T00:00:00.000Z",
                             issues_opened_M0="")],
            "withgh": [record("pkg:npm/withgh@1.0.0", "2026-01-01T00:00:00.000Z",
                              issues_opened_M0="0")],  # a filled 0 counts as filled
        }
        both = predict_packages(constant(-2.0), groups, PRED, github_model=constant(0.0))
        self.assertAlmostEqual(both["plain"]["high"], 0.1353352832, places=6)
        self.assertAlmostEqual(both["withgh"]["high"], 1.0)
        single = predict_packages(constant(-2.0), groups, PRED)
        self.assertAlmostEqual(single["withgh"]["high"], 0.1353352832, places=6)

    def test_history_rule_needs_only_the_ghsa_columns(self):
        from model.predict import history_rule
        r = record("pkg:npm/a@1.0.0", "not a timestamp", ghsa_high_count=2, ghsa_high_count_M0=2)
        model = {"prior": {"low": 0.1, "moderate": 0.4, "high": 0.4, "critical": 0.1},
                 "shrink": 2.0, "decay_tau": 180}
        with self.assertRaises(ValueError):
            features.package_features([r], PRED)
        counts = history_rule(model, [r])
        self.assertAlmostEqual(sum(counts.values()), models.decay_rate([2] + [0] * 11, 180))
        self.assertGreater(counts["high"], counts["moderate"])

    def test_hurdle_fit_and_predict(self):
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            self.skipTest("lightgbm not installed")
        import json

        from model.predict import predict_packages

        packages = []
        for i in range(400):
            hot = i % 4 == 0  # every 4th package has advisories before and in the window
            r = record(f"pkg:npm/p{i}@1.0.0", "2026-01-01T00:00:00.000Z",
                       ghsa_high_count=3 if hot else 0, ghsa_high_count_M1=3 if hot else 0)
            targets = {s: 0 for s in features.SEVERITIES}
            if hot:
                targets["high"] = 2
                targets["low"] = 1 if i < 20 else 0  # only 5 packages: low uses the mean
            packages.append({"features": features.package_features([r], PRED),
                             "targets": targets})
        model = models.fit_hurdle(packages, [1.0] * len(packages))
        self.assertIsInstance(model["counts"]["low"], float)
        self.assertIsInstance(model["counts"]["high"], str)
        simple = models.fit_hurdle(packages, [1.0] * len(packages),
                                   classifier_params={"num_leaves": 4})
        self.assertEqual(simple["params"]["classifier"]["num_leaves"], 4)
        self.assertEqual(model["params"]["classifier"]["num_leaves"],
                         models.HURDLE_CLASSIFIER_PARAMS["num_leaves"])
        model = json.loads(json.dumps(model))  # survives saving
        groups = {
            "hot": [record("pkg:npm/hot@1.0.0", "2026-01-01T00:00:00.000Z",
                           ghsa_high_count=3, ghsa_high_count_M1=3)],
            "cold": [record("pkg:npm/cold@1.0.0", "2026-01-01T00:00:00.000Z")],
        }
        pred = predict_packages(model, groups, PRED)
        self.assertGreater(pred["hot"]["high"], 1.0)
        self.assertLess(pred["cold"]["high"], 0.2)
        self.assertGreater(pred["hot"]["low"], pred["cold"]["low"])

    def test_rate_rule_and_blend(self):
        r = record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z", ghsa_high_count=6,
                   ghsa_high_count_M1=2, ghsa_high_count_M8=4)
        f = features.package_features([r], PRED)
        rule = models.predict_rate_rule(f)
        self.assertAlmostEqual(rule["high"], (2 * 90 / 182 + 6 * 90 / 365) / 2)
        self.assertEqual(rule["low"], 0)
        zero = {"kind": "hurdle", "features": [], "classifier": None,
                "counts": {s: 0.0 for s in features.SEVERITIES}}
        import unittest.mock as mock
        with mock.patch.object(models, "predict_hurdle",
                               return_value=[{s: 1.0 for s in features.SEVERITIES}]):
            pred = models.predict_blend({"kind": "blend", "rule_weight": 0.8, "hurdle": zero}, [f])
        self.assertAlmostEqual(pred[0]["high"], 0.8 * rule["high"] + 0.2)
        self.assertAlmostEqual(pred[0]["low"], 0.2)
        prior = {"low": 0.1, "moderate": 0.4, "high": 0.4, "critical": 0.1}
        pooled = models.predict_rate_rule(f, prior, shrink=2.0)
        self.assertAlmostEqual(sum(pooled.values()), rule["high"])  # same total rate
        self.assertAlmostEqual(pooled["high"], rule["high"] * (6 + 0.8) / 8)
        self.assertAlmostEqual(pooled["moderate"], rule["high"] * 0.8 / 8)

    def test_decay_rule(self):
        r = record("pkg:npm/a@1.0.0", "2026-01-01T00:00:00.000Z", ghsa_high_count=6,
                   ghsa_high_count_M1=2, ghsa_high_count_M8=4)
        f = features.package_features([r], PRED)
        self.assertEqual(f["ghsa_monthly"][1], 2)
        self.assertEqual(f["ghsa_monthly"][8], 4)
        # an even rate of one advisory per month gives about 90 / 30.4 per 90 days
        self.assertAlmostEqual(models.decay_rate([1.0] * 12, 180), 90 / 30.4, delta=0.03)
        # the same advisory counts more in a recent month than in an old one
        self.assertGreater(models.decay_rate([1] + [0] * 11, 180),
                           models.decay_rate([0] * 11 + [1], 180))
        prior = {"low": 0.1, "moderate": 0.4, "high": 0.4, "critical": 0.1}
        decayed = models.predict_rate_rule(f, prior, shrink=2.0, tau=180)
        self.assertAlmostEqual(sum(decayed.values()), models.decay_rate(f["ghsa_monthly"], 180))
        self.assertAlmostEqual(decayed["high"], sum(decayed.values()) * (6 + 0.8) / 8)
        self.assertIn("ghsa_monthly", models.LIGHTGBM_EXCLUDE)  # not a tree feature

    def test_prob_no_advisory(self):
        import math
        counts = {"low": 0.0, "moderate": 0.5, "high": 1.0, "critical": 0.1}
        p = models.prob_no_advisory(counts)  # no selection: e^(-count)
        for sev in features.SEVERITIES:
            self.assertAlmostEqual(p[sev], math.exp(-counts[sev]))
        self.assertEqual(p["unknown"], 1.0)
        picked = models.prob_no_advisory(counts, kappa=3)
        self.assertEqual(picked["low"], 1.0)  # a severity with count 0 stays certain
        for sev in ("moderate", "high", "critical"):  # selection makes advisories likelier
            self.assertLess(picked[sev], p[sev])
            self.assertGreaterEqual(picked[sev], 0.0)
        self.assertEqual(models.prob_no_advisory(dict.fromkeys(features.SEVERITIES, 0.0), 3),
                         dict.fromkeys(features.SEVERITIES + ["unknown"], 1.0))
        for bad in (float("nan"), float("inf"), -0.1):  # refused, never clamped to "certain"
            with self.assertRaises(ValueError):
                models.prob_no_advisory(dict(counts, high=bad), 3)

    def test_output_values(self):
        counts = {"low": 0.0, "moderate": 0.5, "high": 1.0, "critical": 0.1}
        self.assertEqual(models.output_values({}, counts), dict(counts, unknown=0.0))
        self.assertEqual(models.output_values({}, None),
                         dict.fromkeys(features.SEVERITIES + ["unknown"], 0.0))
        prob = {"output": models.PROB_OUTPUT, "selection_kappa": 3.0}
        self.assertEqual(models.output_values(prob, counts),
                         models.prob_no_advisory(counts, 3.0))
        self.assertEqual(models.output_values(prob, None),
                         dict.fromkeys(features.SEVERITIES + ["unknown"], 1.0))

    def test_metrics(self):
        mae, rmse, dev = metrics([(1.0, 1.0), (0.0, 2.0)])
        self.assertAlmostEqual(mae, 1.0)
        self.assertAlmostEqual(rmse, 2 ** 0.5)
        self.assertGreater(dev, 0)

    def test_mean_distance(self):
        zero = {s: 0.0 for s in features.SEVERITIES}
        truth = dict(zero, moderate=3.0, high=4.0)
        self.assertAlmostEqual(mean_distance([zero, truth], [truth, truth]), 2.5)  # (5 + 0) / 2


if __name__ == "__main__":
    unittest.main()
