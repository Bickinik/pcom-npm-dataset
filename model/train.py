"""Fit the prediction model on one or more snapshots and store it as one JSON file.

    python -m model.train --snapshot cache/snap_2026-04-01/training_data.sqlite 2026-04-01 \
        --snapshot data_full/training_data.sqlite 2026-07-01 --out model/round1_model.json

The latest snapshot sets the overall level; earlier ones get their own level, which is
dropped (see models.fit_poisson). They also borrow their downloads from the latest one
(see data.borrow_downloads).

--exclude-records FILE leaves out every package that appears in FILE (the records to predict),
so the model never sees the actual outcome of a package it has to predict.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from .backtest import weights_for
from .data import load_packages, read_names
from .features import group_by_package
from .models import (PROB_OUTPUT, fit_blend, fit_hurdle, fit_lightgbm, fit_poisson,
                     save_model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", nargs=2, action="append", required=True,
                        metavar=("SQLITE", "DATE"))
    parser.add_argument("--blind-names", type=Path, default=Path("extra_packages_random.txt"))
    parser.add_argument("--future-weight", type=float, default=1.0)
    parser.add_argument("--advisory-weight", type=float, default=1.0,
                        help="weight of packages with an advisory in the target window "
                             "(the others count 1)")
    parser.add_argument("--kind", choices=["lightgbm", "hurdle", "blend", "poisson"],
                        default="lightgbm",
                        help="hurdle: classifier for any advisory x count models; "
                             "--advisory-weight then applies to the classifier only. "
                             "blend: --rule-weight x rate rule + the rest x hurdle model")
    parser.add_argument("--rule-weight", type=float, default=0.8,
                        help="share of the rate rule in --kind blend")
    parser.add_argument("--decay-tau", type=float,
                        help="--kind blend: rule from the monthly counts weighted by "
                             "e^(-age / tau days) instead of the 6m / 12m mean")
    parser.add_argument("--output", choices=["counts", PROB_OUTPUT], default="counts",
                        help=f"{PROB_OUTPUT}: hand in the probability of no advisory per "
                             "severity, computed from the counts (see models.prob_no_advisory)")
    parser.add_argument("--selection-kappa", type=float, default=1.0,
                        help=f"--output {PROB_OUTPUT}: how much more likely a package with an "
                             "advisory is to be picked for prediction (1 = no selection)")
    parser.add_argument("--downloads-from", nargs=2, metavar=("SQLITE", "DATE"),
                        help="later snapshot to borrow the download columns from, for "
                             "snapshots built with --skip-downloads (see data.borrow_downloads)")
    parser.add_argument("--exclude-records", type=Path,
                        help="records file to predict; its packages are left out of training")
    parser.add_argument("--no-github", action="store_true",
                        help="leave out the issue / PR features (model for records without them)")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="LightGBM setting to override, e.g. --param n_estimators=600")
    parser.add_argument("--classifier-param", action="append", default=[], metavar="NAME=VALUE",
                        help="--kind hurdle / blend: setting of the hurdle's classifier, e.g. "
                             "--classifier-param num_leaves=4")
    parser.add_argument("--exclude", action="append", default=[], metavar="PREFIX",
                        help="leave out the features whose name starts with PREFIX")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    blind = read_names(args.blind_names)
    excluded: set[str] = set()
    if args.exclude_records:
        from .predict import read_input
        excluded = set(group_by_package(read_input(args.exclude_records)))
    snapshots = sorted((date.fromisoformat(d), Path(p)) for p, d in args.snapshot)
    last_date, last_path = snapshots[-1]
    packages, period = [], []
    for snap_date, path in snapshots:
        shift = (last_date.year - snap_date.year) * 12 + last_date.month - snap_date.month
        donor = (last_path, shift) if shift else None
        if args.downloads_from:
            d = date.fromisoformat(args.downloads_from[1])
            donor = (Path(args.downloads_from[0]),
                     (d.year - snap_date.year) * 12 + d.month - snap_date.month)
        loaded = load_packages(path, snap_date, blind, downloads_from=donor)
        kept = [p for p in loaded if p["name"] not in excluded
                and (p["origin"] != "future" or args.future_weight > 0)]
        packages += kept
        period += [1.0 if shift else 0.0] * len(kept)
        print(f"{snap_date}: {len(kept)} packages ({len(loaded) - len(kept)} left out)")
    base_weights = weights_for(packages, args.future_weight)
    weights = [w * (args.advisory_weight if sum(p["targets"].values()) > 0 else 1.0)
               for w, p in zip(base_weights, packages)]
    other = period if any(period) else None
    classifier_params = {}
    for item in args.classifier_param:
        name, _, value = item.partition("=")
        classifier_params[name] = float(value) if "." in value else int(value)
    if args.kind in ("hurdle", "blend"):
        if other is not None or args.param or args.no_github:
            parser.error(f"--kind {args.kind} takes one snapshot and no --param / --no-github")
        if args.kind == "hurdle":
            model = fit_hurdle(packages, weights, base_weights, exclude=tuple(args.exclude),
                               classifier_params=classifier_params)
        else:
            model = fit_blend(packages, weights, args.rule_weight, base_weights,
                              exclude=tuple(args.exclude), decay_tau=args.decay_tau,
                              classifier_params=classifier_params)
    elif args.kind == "lightgbm":
        params = {}
        for item in args.param:
            name, _, value = item.partition("=")
            params[name] = float(value) if "." in value else int(value)
        model = fit_lightgbm(packages, weights, other, github=not args.no_github,
                             params=params, exclude=tuple(args.exclude))
    else:
        model = fit_poisson(packages, weights, other_period=other)
    if args.output == PROB_OUTPUT:
        model["output"] = PROB_OUTPUT
        model["selection_kappa"] = args.selection_kappa
    model["trained_on"] = [d.isoformat() for d, _ in snapshots]
    model["future_weight"] = args.future_weight
    model["advisory_weight"] = args.advisory_weight
    save_model(model, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
