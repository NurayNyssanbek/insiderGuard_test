"""Read model of the analyst console.

Pre-defense 1: reads the files written by `insiderguard run` (outputs/<dataset>/) and the feature table.
Pre-defense 2: the same methods will query PostgreSQL; the API and templates stay unchanged.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.schema import DOMAIN, FEATURES, NICE, SCENARIO_NAMES

VERDICTS = {"confirmed": "Confirmed", "benign": "Benign", "follow_up": "In review"}
STATUS_ORDER = ["New", "In review", "Confirmed", "Benign"]


class NotReady(RuntimeError):
    """Raised when `insiderguard run` has not produced the outputs yet."""


class Repository:
    def __init__(self, out_dir: Path, features_path: Path | None = None):
        self.out_dir = Path(out_dir)
        self._features_path = features_path
        self._lock = threading.Lock()
        if not (self.out_dir / "meta.json").exists():
            raise NotReady(f"no results in {self.out_dir}; run `insiderguard run` first")

    # ---- raw files ------------------------------------------------------
    @cached_property
    def meta(self) -> dict:
        return json.loads((self.out_dir / "meta.json").read_text())

    @cached_property
    def results(self) -> dict:
        p = self.out_dir / "results.json"
        return json.loads(p.read_text()) if p.exists() else {}

    @cached_property
    def norms(self) -> dict:
        return json.loads((self.out_dir / "norms.json").read_text())

    @cached_property
    def scores(self) -> pd.DataFrame:
        return pd.read_parquet(self.out_dir / "scores.parquet")

    @cached_property
    def alerts(self) -> pd.DataFrame:
        a = pd.read_parquet(self.out_dir / "alerts.parquet")
        return a.set_index("alert_id", drop=False)

    @cached_property
    def users(self) -> pd.DataFrame:
        return pd.read_parquet(self.out_dir / "users.parquet").set_index("user", drop=False)

    @cached_property
    def features(self) -> pd.DataFrame:
        path = Path(self._features_path or self.meta["features_path"])
        cols = ["user", "day", *FEATURES]
        return pd.read_parquet(path, columns=cols).sort_values(["user", "day"]).reset_index(drop=True)

    # ---- verdicts -------------------------------------------------------
    @property
    def _verdict_path(self) -> Path:
        return self.out_dir / "verdicts.json"

    def verdicts(self) -> dict[str, dict]:
        p = self._verdict_path
        return json.loads(p.read_text()) if p.exists() else {}

    def set_verdict(self, alert_id: str, verdict: str, comment: str = "", analyst: str = "analyst") -> dict:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(VERDICTS)}")
        if alert_id not in self.alerts.index:
            raise KeyError(alert_id)
        record = {"verdict": verdict, "status": VERDICTS[verdict], "comment": comment[:1000],
                  "analyst": analyst[:64], "at": datetime.now(UTC).isoformat(timespec="seconds")}
        with self._lock:
            data = self.verdicts()
            data[alert_id] = record
            tmp = self._verdict_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2))
            tmp.replace(self._verdict_path)
        return record

    def status_of(self, alert_ids: pd.Index) -> pd.Series:
        v = self.verdicts()
        return pd.Series([v.get(a, {}).get("status", "New") for a in alert_ids], index=alert_ids)

    # ---- days -----------------------------------------------------------
    @property
    def k_main(self) -> int:
        return int(self.meta["k_main"])

    def alert_days(self) -> list[int]:
        return sorted(self.alerts["day_index"].unique().tolist())

    def default_day(self) -> int:
        days = self.alert_days()
        return int(days[-1]) if days else int(self.scores["day_index"].max())

    def day_date(self, day_index: int) -> str:
        first = pd.Timestamp(self.meta["first_day"])
        return str((first + pd.Timedelta(days=int(day_index) - 1)).date())

    # ---- alerts ---------------------------------------------------------
    def queue(self, day_index: int, k: int | None = None, status: str | None = None) -> pd.DataFrame:
        k = k or self.k_main
        a = self.alerts[(self.alerts["day_index"] == day_index) & (self.alerts["rank"] <= k)].copy()
        a["status"] = self.status_of(a.index)
        a = a.join(self.users[["role", "department"]], on="user")
        a["top_reason"] = [json.loads(r)[0] if r else None for r in a["reasons"]]
        if status and status != "All":
            a = a[a["status"] == status]
        return a.sort_values("rank")

    def status_counts(self, day_index: int, k: int | None = None) -> dict[str, int]:
        q = self.queue(day_index, k)
        counts = q["status"].value_counts().to_dict()
        return {"All": len(q), **{s: int(counts.get(s, 0)) for s in STATUS_ORDER}}

    def alert(self, alert_id: str) -> dict:
        if alert_id not in self.alerts.index:
            raise KeyError(alert_id)
        row = self.alerts.loc[alert_id]
        day_rows = self.scores[self.scores["day_index"] == row["day_index"]]
        idx = day_rows.index[day_rows["user"] == row["user"]][0]
        components = []
        for key, name in self.meta["detectors"].items():
            if key == "hybrid" or key not in day_rows:
                continue
            pct = float(day_rows[key].rank(pct=True).loc[idx])
            components.append({"key": key, "name": name, "percentile": pct,
                               "in_hybrid": key in self.meta["hybrid_components"]})
        reasons = json.loads(row["reasons"])
        for r in reasons:
            r["history"] = self.feature_history(row["user"], row["day"], r["feature"])
        status = self.verdicts().get(alert_id, {})
        user = self.users.loc[row["user"]].to_dict() if row["user"] in self.users.index else {"user": row["user"]}
        return {
            "alert": row.to_dict(), "reasons": reasons, "components": components,
            "verdict": status, "status": status.get("status", "New"), "user": user,
            "n_scored": int(len(day_rows)), "date": self.day_date(int(row["day_index"])),
            "scenario_name": SCENARIO_NAMES.get(int(row["scenario"]), "") if row["label"] else "",
            "user_alerts": self.user_alerts(row["user"]).head(5).to_dict("records"),
        }

    # ---- users ----------------------------------------------------------
    def user_alerts(self, user: str) -> pd.DataFrame:
        a = self.alerts[(self.alerts["user"] == user) & (self.alerts["rank"] <= self.k_main)].copy()
        a["status"] = self.status_of(a.index)
        a["top_reason"] = [json.loads(r)[0] for r in a["reasons"]]
        return a.sort_values("day", ascending=False)

    def list_users(self, search: str = "", role: str = "", show: str = "alerts") -> pd.DataFrame:
        u = self.users.copy()
        if search:
            s = search.lower()
            u = u[u["user"].str.lower().str.contains(s, regex=False)
                  | u["role"].fillna("").str.lower().str.contains(s, regex=False)]
        if role:
            u = u[u["role"] == role]
        if show == "alerts":
            u = u[u["alerts"] > 0]
        elif show == "cold":
            u = u[u["cold_start_now"]]
        return u.sort_values(["max_score", "alerts"], ascending=False)

    def roles(self) -> list[str]:
        return sorted(self.users["role"].dropna().unique().tolist())

    def _user_frame(self, user: str) -> pd.DataFrame:
        f = self.features
        X = f[f["user"] == user].reset_index(drop=True)
        med = self.norms["hour_medians"]
        for c, v in med.items():
            X[c] = X[c].fillna(v)
        return X

    def feature_history(self, user: str, day, feature: str, n: int = 30) -> list[dict]:
        X = self._user_frame(user)
        X = X[X["day"] <= pd.Timestamp(day)].tail(n)
        return [{"day": str(d.date()), "value": float(v)} for d, v in zip(X["day"], X[feature], strict=True)]

    def user_profile(self, user: str, day_index: int | None = None) -> dict:
        if user not in self.users.index:
            raise KeyError(user)
        s = self.scores[self.scores["user"] == user].sort_values("day")
        if day_index is None:
            alerts = self.user_alerts(user)
            day_index = int(alerts["day_index"].iloc[0]) if len(alerts) else int(s["day_index"].max())
        s_upto = s[s["day_index"] <= day_index]
        series = s_upto.tail(40)
        X = self._user_frame(user)
        cfg = self.norms["profile"]
        X_upto = X[X["day"] <= s_upto["day"].max()] if len(s_upto) else X.head(0)
        today = X_upto.iloc[-1] if len(X_upto) else None
        past = X_upto.iloc[:-1].tail(cfg["window"])
        cold = len(past) < cfg["min_days"]
        gmean, gstd = self.norms["global_mean"], self.norms["global_std"]
        norms = []
        for f in FEATURES:
            mean = float(past[f].mean()) if not cold else gmean[f]
            std = float(past[f].std()) if not cold else gstd[f]
            value = float(today[f]) if today is not None else float("nan")
            z = (value - mean) / ((std if not np.isnan(std) else 0) + cfg["sd_smoothing"])
            norms.append({"feature": f, "label": NICE[f], "domain": DOMAIN[f], "mean": mean, "std": std,
                          "value": value, "z": z, "org": gmean[f]})
        norms.sort(key=lambda r: -r["z"])
        # personal deviation heatmap: last 10 days x the 5 most deviating features today
        heat_days = X_upto.tail(10)
        heat = []
        for r in norms[:5]:
            f = r["feature"]
            cells = []
            for i in heat_days.index:
                hist = X_upto.loc[:i].iloc[:-1].tail(cfg["window"])
                if len(hist) < cfg["min_days"]:
                    cells.append(None)
                    continue
                z = (X_upto.at[i, f] - hist[f].mean()) / (hist[f].std() + cfg["sd_smoothing"])
                cells.append(float(z))
            heat.append({"feature": f, "label": NICE[f], "cells": cells})
        return {
            "user": self.users.loc[user].to_dict(), "day_index": day_index, "date": self.day_date(day_index),
            "series": [{"day_index": int(d), "score": float(v), "in_queue": bool(r <= self.k_main)}
                       for d, v, r in zip(series["day_index"], series["hybrid"], series["rank"], strict=True)],
            "norms": norms, "cold": cold,
            "heat_days": [int(d) for d in s_upto.tail(10)["day_index"]], "heat": heat,
            "alerts": self.user_alerts(user).head(8).to_dict("records"),
        }

    # ---- dashboard ------------------------------------------------------
    def dashboard(self, day_index: int) -> dict:
        s = self.scores
        today = s[s["day_index"] == day_index]
        window = s[(s["day_index"] > day_index - 30) & (s["day_index"] <= day_index)]
        verdicts = self.verdicts()
        a = self.alerts[self.alerts["rank"] <= self.k_main]
        recent = a[(a["day_index"] > day_index - 7) & (a["day_index"] <= day_index)]
        status = self.status_of(recent.index)
        confirmed_days = {a.at[k, "day_index"] for k, v in verdicts.items()
                          if v.get("verdict") == "confirmed" and k in a.index}
        strong = window[window["personal_stat"] >= 3].groupby("day_index").size()
        activity = [{"day_index": int(d), "strong": int(strong.get(d, 0)),
                     "confirmed": int(sum(1 for k, v in verdicts.items() if v.get("verdict") == "confirmed"
                                          and k in a.index and a.at[k, "day_index"] == d))}
                    for d in sorted(window["day_index"].unique())]
        domains = pd.Series([json.loads(r)[0]["domain"] for r in recent["reasons"]]).value_counts()
        return {
            "day_index": day_index, "date": self.day_date(day_index),
            "users": int(len(self.users)), "active_today": int(len(today)),
            "cold_today": int(today["cold_start"].sum()), "alerts_today": int(min(self.k_main, len(today))),
            "open_week": int((status == "New").sum()), "confirmed_week": int((status == "Confirmed").sum()),
            "reviewed_week": int((status != "New").sum()), "activity": activity,
            "confirmed_days": sorted(int(d) for d in confirmed_days),
            "domains": [{"name": k, "n": int(v)} for k, v in domains.items()],
            "latest": self.queue(day_index, 5).to_dict("records"),
        }

    # ---- model analytics ------------------------------------------------
    def metrics_view(self) -> dict:
        res = self.results
        if not res:
            return {}
        k = int(res["meta"]["k_main"])
        main = {r["key"]: r for r in res["main"]}
        seeds = {r["key"]: r for r in res["seeds"]}
        ks = sorted({r["K"] for r in res["all_k"]})
        pivot: dict[str, dict] = {}
        for r in res["all_k"]:
            pivot.setdefault(r["key"], {"model": r["model"]})[r["K"]] = r["recall"]

        def rec(key: str) -> float:
            return main[key]["recall"] if key in main else float("nan")

        singles = [key for key in main if key != "hybrid"]
        best_single = max(singles, key=rec) if singles else None
        hyb = main.get("hybrid", {})
        exp = res.get("explanation", {})
        h1 = [(main[p]["model"], rec(p), main[g]["model"], rec(g))
              for p, g in (("personal_stat", "global_stat"), ("profile_if", "global_if")) if p in main and g in main]
        hypotheses = [
            {"id": "H1", "text": f"Personal profile raises Recall@{k} over the global version",
             "ok": all(a > b for _, a, _, b in h1),
             "detail": "; ".join(f"{pa}: {a:.3f} vs {ga}: {b:.3f}" for pa, a, ga, b in h1)},
            {"id": "H2", "text": "Hybrid beats the best single detector",
             "ok": bool(best_single) and rec("hybrid") > rec(best_single),
             "detail": f"hybrid {rec('hybrid'):.3f} vs {main[best_single]['model']} {rec(best_single):.3f}"
             if best_single else ""},
            {"id": "H3", "text": "Explanations match the scenario in ≥ 70% of detected cases",
             "ok": (exp.get("match_rate") or 0) >= 0.7,
             "detail": f"{(exp.get('match_rate') or 0):.1%} of {exp.get('detected_true_positives', 0)} detected malicious user-days"},
        ]
        gif = rec("global_if")
        return {
            "k": k, "ks": ks, "meta": res["meta"], "hybrid": res["hybrid"], "runtime": res.get("runtime", {}),
            "rows": [{**r, "seed_mean": seeds.get(key, {}).get("recall_mean"),
                      "seed_std": seeds.get(key, {}).get("recall_std")} for key, r in main.items()],
            "pivot": list(pivot.values()), "hypotheses": hypotheses, "explanation": exp,
            "tiles": {"positives": hyb.get("positives"), "hits": hyb.get("hits"),
                      "ratio": (rec("hybrid") / gif) if gif else None, "precision": hyb.get("precision"),
                      "insiders": f"{hyb.get('insiders_caught')} / {hyb.get('insiders_total')}"},
            "max_recall": max([r["recall"] for r in main.values()] + [1e-9]),
        }
