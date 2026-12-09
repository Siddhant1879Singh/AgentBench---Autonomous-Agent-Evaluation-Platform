"""Statistical regression detection across model versions and agent configurations."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2, norm, ttest_ind

from agentbench.schemas import (
    CategoryDelta,
    RegressionReport,
    RegressionVerdict,
    RunRecord,
    RunStatus,
    TaskFlip,
)


def _two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Two-sided two-proportion z-test returning (z_stat, p_value)."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1 = k1 / n1
    p2 = k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(1e-12, pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)))
    if se < 1e-9 or pooled in (0.0, 1.0):
        return 0.0, 1.0
    z = (p2 - p1) / se
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return round(z, 4), round(p_val, 6)


def _mcnemar_p_value(b_pass_to_fail: int, c_fail_to_pass: int) -> float:
    """Continuity-corrected McNemar's test on paired binary outcomes."""
    total = b_pass_to_fail + c_fail_to_pass
    if total == 0:
        return 1.0
    stat = ((abs(b_pass_to_fail - c_fail_to_pass) - 1.0) ** 2) / total
    stat = max(0.0, stat)
    return round(float(1.0 - chi2.cdf(stat, df=1)), 6)


class RegressionDetector:
    """Detects statistically significant regressions between baseline and candidate runs."""

    def __init__(
        self,
        pass_rate_drop_threshold: float = 0.03,
        p_value_threshold: float = 0.05,
    ) -> None:
        self.pass_rate_drop_threshold = pass_rate_drop_threshold
        self.p_value_threshold = p_value_threshold

    def compare(
        self,
        baseline_experiment_id: str,
        candidate_experiment_id: str,
        baseline_model: str,
        candidate_model: str,
        baseline_runs: list[RunRecord],
        candidate_runs: list[RunRecord],
    ) -> RegressionReport:
        b_valid = [r for r in baseline_runs if r.status == RunStatus.COMPLETED]
        c_valid = [r for r in candidate_runs if r.status == RunStatus.COMPLETED]

        if not b_valid or not c_valid:
            raise ValueError("Both baseline and candidate experiments must have completed runs.")

        b_pass_count = sum(1 for r in b_valid if r.passed)
        c_pass_count = sum(1 for r in c_valid if r.passed)
        b_pass_rate = b_pass_count / len(b_valid)
        c_pass_rate = c_pass_count / len(c_valid)
        pass_delta = c_pass_rate - b_pass_rate

        b_scores = [r.final_score for r in b_valid]
        c_scores = [r.final_score for r in c_valid]
        b_avg = float(np.mean(b_scores))
        c_avg = float(np.mean(c_scores))
        score_delta = c_avg - b_avg

        z_stat, z_p = _two_proportion_z_test(
            b_pass_count, len(b_valid), c_pass_count, len(c_valid)
        )

        if np.std(b_scores) == 0 and np.std(c_scores) == 0:
            t_stat, t_p = 0.0, 1.0
        else:
            t_res = ttest_ind(c_scores, b_scores, equal_var=False)
            t_stat = 0.0 if np.isnan(t_res.statistic) else float(t_res.statistic)
            t_p = 1.0 if np.isnan(t_res.pvalue) else float(t_res.pvalue)

        # Paired task flips keyed by (task_id, seed)
        b_map = {(r.task_id, r.seed): r for r in b_valid}
        c_map = {(r.task_id, r.seed): r for r in c_valid}
        paired_keys = sorted(set(b_map.keys()) & set(c_map.keys()))

        regressions: list[TaskFlip] = []
        improvements: list[TaskFlip] = []
        for key in paired_keys:
            br = b_map[key]
            cr = c_map[key]
            if br.passed and not cr.passed:
                regressions.append(
                    TaskFlip(
                        task_id=br.task_id,
                        category=br.category,
                        baseline_passed=True,
                        candidate_passed=False,
                        baseline_score=br.final_score,
                        candidate_score=cr.final_score,
                        flip_type="PASS_TO_FAIL",
                    )
                )
            elif not br.passed and cr.passed:
                improvements.append(
                    TaskFlip(
                        task_id=br.task_id,
                        category=br.category,
                        baseline_passed=False,
                        candidate_passed=True,
                        baseline_score=br.final_score,
                        candidate_score=cr.final_score,
                        flip_type="FAIL_TO_PASS",
                    )
                )

        mcnemar_p = _mcnemar_p_value(len(regressions), len(improvements))

        # Overall verdict
        overall_verdict = self._classify_verdict(
            pass_delta=pass_delta,
            p_value=min(z_p, t_p, mcnemar_p) if paired_keys else min(z_p, t_p),
        )

        # Category breakdown
        categories = sorted({r.category for r in b_valid} | {r.category for r in c_valid})
        breakdown: list[CategoryDelta] = []
        alerts: list[str] = []

        for cat in categories:
            bc = [r for r in b_valid if r.category == cat]
            cc = [r for r in c_valid if r.category == cat]
            if not bc or not cc:
                continue
            bp_cnt = sum(1 for r in bc if r.passed)
            cp_cnt = sum(1 for r in cc if r.passed)
            bp_rate = bp_cnt / len(bc)
            cp_rate = cp_cnt / len(cc)
            cat_delta = cp_rate - bp_rate
            _, cat_p = _two_proportion_z_test(bp_cnt, len(bc), cp_cnt, len(cc))
            cat_verdict = self._classify_verdict(cat_delta, cat_p)
            b_cat_avg = float(np.mean([r.final_score for r in bc]))
            c_cat_avg = float(np.mean([r.final_score for r in cc]))
            breakdown.append(
                CategoryDelta(
                    category=cat,
                    baseline_runs=len(bc),
                    candidate_runs=len(cc),
                    baseline_pass_rate=round(bp_rate, 4),
                    candidate_pass_rate=round(cp_rate, 4),
                    pass_rate_delta=round(cat_delta, 4),
                    baseline_avg_score=round(b_cat_avg, 4),
                    candidate_avg_score=round(c_cat_avg, 4),
                    score_delta=round(c_cat_avg - b_cat_avg, 4),
                    p_value=cat_p,
                    verdict=cat_verdict,
                )
            )
            if cat_verdict == RegressionVerdict.REGRESSION:
                alerts.append(
                    f"Category '{cat}' regressed by {cat_delta * 100:.1f}pp (p={cat_p:.4f})"
                )

        b_lat = [r.latency_ms for r in b_valid]
        c_lat = [r.latency_ms for r in c_valid]
        p50_delta = float(np.percentile(c_lat, 50) - np.percentile(b_lat, 50))
        p95_delta = float(np.percentile(c_lat, 95) - np.percentile(b_lat, 95))
        cost_delta = sum(r.cost_usd for r in c_valid) - sum(r.cost_usd for r in b_valid)

        if overall_verdict == RegressionVerdict.REGRESSION:
            alerts.insert(
                0,
                f"Overall pass rate dropped by {abs(pass_delta) * 100:.1f}pp "
                f"({b_pass_rate * 100:.1f}% -> {c_pass_rate * 100:.1f}%).",
            )

        return RegressionReport(
            baseline_experiment_id=baseline_experiment_id,
            candidate_experiment_id=candidate_experiment_id,
            baseline_model=baseline_model,
            candidate_model=candidate_model,
            paired_tasks=len(paired_keys),
            baseline_pass_rate=round(b_pass_rate, 4),
            candidate_pass_rate=round(c_pass_rate, 4),
            pass_rate_delta=round(pass_delta, 4),
            baseline_avg_score=round(b_avg, 4),
            candidate_avg_score=round(c_avg, 4),
            score_delta=round(score_delta, 4),
            z_stat=z_stat,
            z_p_value=z_p,
            welch_t_stat=round(t_stat, 4),
            welch_p_value=round(t_p, 6),
            mcnemar_p_value=mcnemar_p,
            p50_latency_delta_ms=round(p50_delta, 2),
            p95_latency_delta_ms=round(p95_delta, 2),
            cost_delta_usd=round(cost_delta, 6),
            overall_verdict=overall_verdict,
            category_breakdown=breakdown,
            regressions=regressions,
            improvements=improvements,
            alerts=alerts,
        )

    def _classify_verdict(self, pass_delta: float, p_value: float) -> RegressionVerdict:
        if pass_delta <= -self.pass_rate_drop_threshold and p_value <= self.p_value_threshold:
            return RegressionVerdict.REGRESSION
        if pass_delta >= self.pass_rate_drop_threshold and p_value <= self.p_value_threshold:
            return RegressionVerdict.IMPROVEMENT
        return RegressionVerdict.NEUTRAL
