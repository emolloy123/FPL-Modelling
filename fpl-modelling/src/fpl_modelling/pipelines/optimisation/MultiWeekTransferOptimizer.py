"""Plan transfers over several gameweeks at once.

One integer programme covers the next ``H`` weeks: a squad, starting XI and
captain for each week, the transfers between them, free transfers banked
from week to week, hits and the bank. The objective is the weighted sum of
each week's predicted points (XI plus captain) minus hits. Only the first
week's transfers are made; next week the plan is solved again with fresh
predictions (a rolling horizon).

With ``H = 1`` this is the single-week ``TransferOptimizer``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pulp

from .BaseOptimizer import BaseOptimizer
from .TransferOptimizer import TransferOptimizer

logger = logging.getLogger(__name__)


class MultiWeekTransferOptimizer:
    FORMATIONS = BaseOptimizer.FORMATIONS
    POSITION_REQUIREMENTS = BaseOptimizer.POSITION_REQUIREMENTS

    def __init__(self, players: pd.DataFrame, points: np.ndarray, current_squad: pd.DataFrame):
        """``players``: one row per candidate with ``player_id``, ``position_name``,
        ``team_id`` and ``transfer_cost`` (buying price). ``points``: predicted
        points, one row per candidate and one column per week. ``current_squad``:
        the 15 owned players with ``player_id``, ``now_cost`` and
        ``purchase_price``; all of them must be candidates."""
        if players["player_id"].duplicated().any():
            raise ValueError("player_id must be unique")
        self.ids = players["player_id"].to_list()
        missing = set(current_squad["player_id"]) - set(self.ids)
        if missing:
            raise ValueError(f"Current squad players missing from candidates: {sorted(missing)}")
        self.points = np.asarray(points, dtype=float)
        if self.points.shape[0] != len(self.ids):
            raise ValueError("points needs one row per candidate")
        self.weeks = self.points.shape[1]
        self.position = dict(zip(self.ids, players["position_name"]))
        self.team = dict(zip(self.ids, players["team_id"]))
        self.buy = dict(zip(self.ids, players["transfer_cost"].astype(float)))
        self.owned = set(current_squad["player_id"])
        self.sell = dict(self.buy)
        for _, row in current_squad.iterrows():
            self.sell[row["player_id"]] = TransferOptimizer.selling_price(row["purchase_price"], row["now_cost"])

    def solve(self, bank: float, free_transfers: int, weights, hit: float = 4, free_per_week: int = 1,
              max_banked: int = 5, max_transfers: int = 15, time_limit: int = 120) -> dict | None:
        """The best plan, or None if the solver fails.

        Returns ``weeks``, one dict per week with ``squad``, ``starters``,
        ``captain``, ``transferred_in``, ``transferred_out``, ``transfers``,
        ``hits`` (paid transfers), ``free_transfers`` (available that week)
        and ``expected_points`` (XI plus captain); and ``objective``.
        """
        P, K = self.ids, range(self.weeks)
        weights = list(weights)[: self.weeks]
        prob = pulp.LpProblem("FPL_Multi_Week_Transfers", pulp.LpMaximize)
        B = pulp.LpBinary
        x = pulp.LpVariable.dicts("squad", (P, K), cat=B)
        t_in = pulp.LpVariable.dicts("in", (P, K), cat=B)
        t_out = pulp.LpVariable.dicts("out", (P, K), cat=B)
        s = pulp.LpVariable.dicts("start", (P, K), cat=B)
        c = pulp.LpVariable.dicts("captain", (P, K), cat=B)
        f = pulp.LpVariable.dicts("formation", (list(self.FORMATIONS), K), cat=B)
        n = pulp.LpVariable.dicts("transfers", K, lowBound=0, upBound=max_transfers, cat="Integer")
        h = pulp.LpVariable.dicts("hits", K, lowBound=0, cat="Integer")
        ft = pulp.LpVariable.dicts("free", K, lowBound=0, upBound=max(max_banked, free_transfers), cat="Integer")
        money = pulp.LpVariable.dicts("bank", K, lowBound=0)

        prob += pulp.lpSum(
            weights[k] * (pulp.lpSum(self.points[i, k] * (s[p][k] + c[p][k]) for i, p in enumerate(P)) - hit * h[k])
            for k in K
        ) + 1e-3 * pulp.lpSum(ft[k] for k in K)  # tie-break: report the free transfers actually banked

        prob += ft[0] == free_transfers
        for k in K:
            for p in P:
                before = (1 if p in self.owned else 0) if k == 0 else x[p][k - 1]
                prob += x[p][k] == before + t_in[p][k] - t_out[p][k]
                prob += t_in[p][k] <= 1 - before
                prob += t_out[p][k] <= before
                prob += s[p][k] <= x[p][k]
                prob += c[p][k] <= s[p][k]
            prob += n[k] == pulp.lpSum(t_in[p][k] for p in P)
            prob += pulp.lpSum(t_out[p][k] for p in P) == n[k]
            # Paid transfers: those beyond the free ones (never more than made).
            prob += h[k] >= n[k] - ft[k]
            prob += h[k] <= n[k]
            if k + 1 in K:
                # Unused free transfers carry over, up to the cap.
                prob += ft[k + 1] <= ft[k] - (n[k] - h[k]) + free_per_week
                prob += ft[k + 1] <= max_banked
            before_bank = bank if k == 0 else money[k - 1]
            prob += money[k] == before_bank - pulp.lpSum(self.buy[p] * t_in[p][k] for p in P) \
                + pulp.lpSum(self.sell[p] * t_out[p][k] for p in P)

            prob += pulp.lpSum(x[p][k] for p in P) == 15
            for pos, required in self.POSITION_REQUIREMENTS.items():
                prob += pulp.lpSum(x[p][k] for p in P if self.position[p] == pos) == required
            for team in set(self.team.values()):
                prob += pulp.lpSum(x[p][k] for p in P if self.team[p] == team) <= 3

            prob += pulp.lpSum(s[p][k] for p in P) == 11
            prob += pulp.lpSum(s[p][k] for p in P if self.position[p] == "Goalkeeper") == 1
            prob += pulp.lpSum(f[name][k] for name in self.FORMATIONS) == 1
            for pos in ("Defender", "Midfielder", "Forward"):
                prob += pulp.lpSum(s[p][k] for p in P if self.position[p] == pos) == \
                    pulp.lpSum(counts[pos] * f[name][k] for name, counts in self.FORMATIONS.items())
            prob += pulp.lpSum(c[p][k] for p in P) == 1

        prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit))
        if pulp.LpStatus[prob.status] != "Optimal":
            logger.warning("Multi-week solver status: %s", pulp.LpStatus[prob.status])
            return None

        on = lambda var: var.value() is not None and var.value() > 0.5
        weeks = []
        for k in K:
            starters = [p for p in P if on(s[p][k])]
            captain = next(p for p in P if on(c[p][k]))
            index = {p: i for i, p in enumerate(P)}
            weeks.append({
                "squad": [p for p in P if on(x[p][k])],
                "starters": starters,
                "captain": captain,
                "transferred_in": [p for p in P if on(t_in[p][k])],
                "transferred_out": [p for p in P if on(t_out[p][k])],
                "transfers": int(round(n[k].value())),
                "hits": int(round(h[k].value())),
                "free_transfers": int(round(ft[k].value())),
                "expected_points": float(sum(self.points[index[p], k] for p in starters) + self.points[index[captain], k]),
            })
        objective = sum(w * (week["expected_points"] - hit * week["hits"]) for w, week in zip(weights, weeks))
        return {"weeks": weeks, "objective": float(objective)}
