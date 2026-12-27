"""Planned comparisons between conditions, kept free of plotting imports.

``microscopy.analysis`` selects matplotlib's Agg backend when imported, which stops notebook figures from
displaying, so code that only needs the test imports it from here.
"""

from itertools import combinations
from math import comb

import numpy as np
from scipy.stats import rankdata


def pairwise(values, pairs, unit="field", allow_field=False, min_units=2):
    """Compare unit medians for the requested pairs of conditions; one result row per metric and pair.

    ``values`` has the columns condition, metric, value and ``unit``. A pair that cannot be tested keeps
    ``p_raw`` empty and says why in ``status``. Holm correction covers every requested row.
    """
    if min_units < 2:
        raise ValueError("min_units must be at least 2")
    if unit not in {"field", "biological_replicate"}:
        raise ValueError("Inference unit must be field or biological_replicate")
    rows = []
    for metric, g in values.groupby("metric"):
        for a, b in pairs:
            row = {
                "metric": metric,
                "condition_1": a,
                "condition_2": b,
                "unit": unit,
                "p_raw": None,
                "p_holm": None,
            }
            if unit == "field" and not allow_field:
                row["status"] = "field_exchangeability_not_confirmed"
                rows.append(row)
                continue
            if (
                unit == "biological_replicate"
                and g[g.condition.isin([a, b])][unit].isna().any()
            ):
                row["status"] = "missing_biological_replicate"
                rows.append(row)
                continue
            subset = g[g.condition.isin([a, b])]
            if subset.groupby(unit).condition.nunique().max() > 1:
                row["status"] = "paired_design_requires_another_test"
                rows.append(row)
                continue
            units = subset.groupby(["condition", unit]).value.median().dropna()
            x = (
                units.loc[a].to_numpy()
                if a in units.index.get_level_values(0)
                else np.array([])
            )
            y = (
                units.loc[b].to_numpy()
                if b in units.index.get_level_values(0)
                else np.array([])
            )
            row.update(
                n_units_1=len(x),
                n_units_2=len(y),
                median_1=float(np.median(x)) if len(x) else None,
                median_2=float(np.median(y)) if len(y) else None,
            )
            if min(len(x), len(y)) < min_units:
                row["status"] = "insufficient_units"
                rows.append(row)
                continue
            ranks = rankdata(np.r_[x, y])
            n1 = len(x)
            center = n1 * (len(ranks) + 1) / 2
            observed = abs(ranks[:n1].sum() - center)
            total = comb(len(ranks), n1)
            if total > 200000:
                row["status"] = "too_many_exact_allocations_use_a_test_adapter"
                rows.append(row)
                continue
            count = sum(
                abs(ranks[list(ix)].sum() - center) >= observed - 1e-12
                for ix in combinations(range(len(ranks)), n1)
            )
            row.update(
                p_raw=count / total,
                status="ok",
                permutations=total,
                method="two-sided exact unpaired rank permutation of unit medians",
            )
            rows.append(row)
    valid = sorted(
        [r for r in rows if r["p_raw"] is not None], key=lambda r: r["p_raw"]
    )
    previous = 0
    for i, row in enumerate(valid):
        previous = max(previous, min(1, row["p_raw"] * (len(rows) - i)))
        row["p_holm"] = previous
    return rows
