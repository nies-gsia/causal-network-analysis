"""Aggregate human judgments of directed causal edges.

Run python aggregate.py for the Water data, or supply individual annotation exports.
"""

import argparse
import glob
import json
import re
import sys
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import pandas as pd

LABELS = ["supported", "not_supported", "uncertain"]
HEAD = [
    "mode",
    "dataset_id",
    "dataset_hash",
    "chapter_name",
    "annotator_id",
    "criteria_version",
    "round",
    "assignment_id",
]
ROUNDS = {"primary": "Rater", "adjudication": "Adjudicator"}
# The local and main-text labels depend on the location of the recorded evidence.

LEVELS = {"label_local": "Local context", "label_body": "Main text", "label": "Entire chapter"}
FIELDS = HEAD + [
    "edge_id",
    "cause",
    "effect",
    "label_local",
    "label_body",
    "label",
    "evidence_scope",
    "evidence_in_ref",
    "evidence_kinds",
    "needs_recheck",
    "reason",
    "reason_codes",
    "evidence_quote",
    "evidence_location",
    "llm_viewed_at",
    "label_before_llm_view",
    "llm_label",
    "evidence_issue",
    "updated_at",
]


def rater(path, dataset_id, assigned=""):
    """Use the assigned rater ID or infer it from the export filename."""
    if assigned:
        return assigned, True
    name = re.sub(r"_submit$", "", path.stem.replace(f"results_{dataset_id}", "")).strip(" _-")
    named = bool(name) and not re.fullmatch(
        r"\(\d+\)", name
    )  # Browsers append (1) to duplicate downloads.
    return (name if named else path.stem), named


def load(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        d = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(d, dict) or d.get("format_version") != 1 or not d.get("judgments"):
            raise ValueError("Unrecognized annotation export")
        a = d.get("assignment") or {}
        if d.get("status") == "incomplete":
            p = d.get("progress") or {}
            WARN.append(
                f"Incomplete submission {path.name}: {p.get('partial', '?')} partial, {p.get('untouched', '?')} untouched"
            )
        for j in d["judgments"]:
            if isinstance(j.get("reason_codes"), list):
                j["reason_codes"] = " / ".join(j["reason_codes"])
        meta = {
            **{k: d.get(k, "") for k in HEAD},
            "round": a.get("round", "primary"),
            "assignment_id": a.get("assignment_id", ""),
            "assigned_annotator": a.get("annotator", ""),
        }
        df = pd.DataFrame([{**meta, **j} for j in d["judgments"]])
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        missing = {"dataset_id", "dataset_hash", "edge_id", "label"} - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        if df.empty:
            raise ValueError("Empty file")
    if "assigned_annotator" not in df.columns:
        df["assigned_annotator"] = ""
    assigned = str(df.assigned_annotator.iloc[0] or "")
    df = df.reindex(columns=FIELDS).astype(object)
    df = df.where(df.notna(), "").astype(str)
    for k in ("needs_recheck", "evidence_issue", "evidence_in_ref"):
        df[k] = df[k].str.lower().isin(["true", "1"])
    if (df["mode"] == "review").any() and not df.llm_label.isin(LABELS).all():
        raise ValueError("Missing model labels in review data")
    bad = set(df.label) | set(df.label_local) | set(df.label_body)
    bad -= set(LABELS) | {""}
    df.loc[df["round"] == "", "round"] = "primary"
    if not df["round"].isin(list(ROUNDS)).all():
        raise ValueError(f"Unknown round: {sorted(set(df['round']) - set(ROUNDS))}")
    if bad:
        raise ValueError(f"Unknown labels: {sorted(bad)}")
    if df.dataset_id.nunique() != 1 or df.dataset_hash.nunique() != 1:
        raise ValueError("Multiple datasets in one export")
    if df.edge_id.duplicated().any():
        raise ValueError("Duplicate edge in submission")
    df["annotator_id"], named = rater(path, df.dataset_id.iloc[0], assigned)
    df["source_file"] = path.name
    df.attrs["named"] = named
    return df


WARN = []  # Warnings from individual exports


def incomplete(x):
    """Count positive judgments without supporting evidence."""
    if (x["mode"] == "review").all():
        return 0
    if "evidence_quote" not in x:
        return None
    return int(((x.label == "supported") & (x.evidence_quote.str.strip() == "")).sum())


def rates(s, n, u):
    """Return the support rate and bounds for uncertain judgments."""

    def pct(a, b):
        return round(100 * a / b, 1) if b else None

    return {
        "precision_excl_uncertain_pct": pct(s, s + n),
        "lower_bound_pct": pct(s, s + n + u),
        "upper_bound_pct": pct(s + u, s + n + u),
    }


def summarise(scope, labels, total, note=""):
    c = Counter(labels)
    s, n, u = (c[x] for x in LABELS)
    unj = total - (s + n + u)
    status = (
        f"Provisional estimate excluding {unj} unresolved edges"
        if unj
        else "Uncertain judgments excluded"
    )
    return {
        "scope": scope,
        "total": total,
        "judged": s + n + u,
        "supported": s,
        "not_supported": n,
        "uncertain": u,
        "unjudged": unj,
        "denominator_excl_uncertain": s + n,
        **rates(s, n, u),
        "status": status,
        "note": note,
    }


def levels(d):
    """Older exports and reviews may only contain whole-chapter judgments."""
    return [k for k in LEVELS if k == "label" or (d[k] != "").any()]


def level_name(k, d):
    return LEVELS[k] if len(levels(d)) > 1 else "Overall"


def refs_only(x):
    """Count judgments supported only by references."""
    return int(((x.label == "supported") & x.label_body.isin(["not_supported", "uncertain"])).sum())


def llm_views(x):
    """Count recorded views of model labels."""
    if "llm_viewed_at" not in x:
        return {}
    seen = x[(x.llm_viewed_at != "") & (x.label != "")]
    before = seen.label_before_llm_view
    return {
        "llm_viewed": len(seen),
        "llm_viewed_before_judging": int((before == "unjudged").sum()),
        "label_changed_after_llm_view": int(
            ((before != "unjudged") & (before != seen.label)).sum()
        ),
    }


def review_counts(x):
    """Count accepted and revised model judgments."""
    done = x[x.label != ""]
    ok = int((done.label == done.llm_label).sum())
    return {
        "approved": ok,
        "revised": len(done) - ok,
        "approval_pct": round(100 * ok / len(done), 1) if len(done) else None,
        "evidence_issue": int(done.evidence_issue.sum()),
    }


def review_matrix(df):
    """Cross-tabulate model labels and subsequent review decisions."""
    if "llm_label" not in df:
        return pd.DataFrame()
    d = df[(df["mode"] == "review") & (df.label != "")]
    rows = []
    for (ds, a, l), x in d.groupby(["dataset_id", "annotator_id", "llm_label"]):
        c = Counter(x.label)
        rows.append(
            {
                "dataset_id": ds,
                "reviewer": a,
                "llm_label": l,
                "reviewed": len(x),
                **{f"final_{k}": c[k] for k in LABELS},
                "approval_pct": round(100 * c[l] / len(x), 1),
                "evidence_issue": int(x.evidence_issue.sum()),
            }
        )
    return pd.DataFrame(rows)


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[x] * cb[x] for x in LABELS) / n / n
    return None if pe == 1 else (po - pe) / (1 - pe)


def majority(labels):
    c = Counter(x for x in labels if x).most_common()
    if not c:
        return ""
    return "tie" if len(c) > 1 and c[0][1] == c[1][1] else c[0][0]


def load_water(folder):
    """Read the released Water data and reconstruct the two location-based labels."""
    edges = pd.read_csv(folder / "edges.csv", dtype=str, keep_default_na=False)
    votes = pd.read_csv(folder / "judgments.csv", dtype=str, keep_default_na=False)
    if edges.edge_id.duplicated().any() or set(edges.edge_id) != set(votes.edge_id):
        raise ValueError("Edge identifiers must agree between the two files")
    if votes.duplicated(["edge_id", "rater"]).any() or votes.rater.eq("").any():
        raise ValueError("Each judgment needs a distinct rater for that edge")
    if not votes.label.isin(LABELS).all() or not votes["round"].isin(list(ROUNDS)).all():
        raise ValueError("Unexpected label or assessment round")

    df = votes.rename(columns={"rater": "annotator_id", "evidence": "evidence_kinds"})
    df = df.merge(edges, on="edge_id", validate="many_to_one")
    df["dataset_id"] = "water_A_v1"
    df["chapter_name"] = "IPCC AR6 WGII Chapter 4 (Water)"
    df["criteria_version"] = "2026-12-21b"
    df["mode"] = "annotate"
    df["source_file"] = "judgments.csv"
    positive = df.label.eq("supported")
    if not positive.equals(df.evidence_kinds.ne("")):
        raise ValueError("The Water data require evidence locations for supported judgments only")
    for entry in df.evidence_kinds[positive].str.split("|", regex=False).explode():
        if not re.fullmatch(r"p\d+_[xs]\d+:(main_text|references)(:local)?", entry):
            raise ValueError(f"Invalid evidence location: {entry}")

    local = df.evidence_kinds.str.contains(":local")
    body = df.evidence_kinds.str.contains(":main_text")
    df["label_local"] = df.label.mask(positive & ~local, "not_supported")
    df["label_body"] = df.label.mask(positive & ~body, "not_supported")
    df["evidence_in_ref"] = df.evidence_kinds.str.contains(":references")

    primary = df[df["round"] == "primary"]
    third = df[df["round"] == "adjudication"]
    counts = primary.groupby("edge_id").size().reindex(edges.edge_id, fill_value=0)
    if not counts.eq(2).all():
        raise ValueError("Expected two initial judgments per edge")
    disputed = primary.groupby("edge_id")[list(LEVELS)].nunique().gt(1).any(axis=1)
    if third.edge_id.duplicated().any() or set(third.edge_id) != set(disputed[disputed].index):
        raise ValueError("Expected one additional judgment per disputed edge")
    return df


def aggregate(paths, force=False):
    warnings, frames = [], []
    WARN.clear()
    for p in paths:
        try:
            f = load(p)
            frames.append(f)
            if not f.attrs["named"]:
                warnings.append(f"No rater ID in {Path(p).name}. Using {f.annotator_id.iloc[0]}.")
        except (ValueError, KeyError, OSError, TypeError) as e:
            warnings.append(f"Skipping unreadable export: {Path(p).name}: {e}")
    warnings += WARN
    if not frames:
        raise SystemExit("No valid submissions\n" + "\n".join(warnings))
    kept = []
    for ds in dict.fromkeys(f.dataset_id.iloc[0] for f in frames):
        same = [f for f in frames if f.dataset_id.iloc[0] == ds]
        ref = Counter(f.dataset_hash.iloc[0] for f in same).most_common()
        if len(ref) > 1:
            if not force and ref[0][1] == ref[1][1]:
                raise SystemExit(
                    f"{ds}: Dataset hashes have equal counts. Specify matching files or use --force."
                )
            for f in same:
                if f.dataset_hash.iloc[0] != ref[0][0]:
                    warnings.append(
                        f"Dataset hash mismatch: {f.source_file.iloc[0]}"
                        + (" (included with --force)" if force else " (excluded)")
                    )
            if not force:
                same = [f for f in same if f.dataset_hash.iloc[0] == ref[0][0]]
        kept += same
    for a, b in combinations(kept, 2):
        if a.dataset_id.iloc[0] != b.dataset_id.iloc[0]:
            continue
        names = f"{a.source_file.iloc[0]} and {b.source_file.iloc[0]}"
        ra, rb = a["round"].iloc[0], b["round"].iloc[0]
        same = (
            a.annotator_id.iloc[0] == b.annotator_id.iloc[0]
            and ra == rb
            and (ra == "primary" or a.assignment_id.iloc[0] == b.assignment_id.iloc[0])
        )
        if same:
            raise SystemExit(
                f"Duplicate submission for {a.annotator_id.iloc[0]} in the same round: {names}"
            )
        m = a[(a.label != "") & (a.updated_at != "")].merge(
            b[b.label != ""], on=["edge_id", "updated_at"]
        )
        if len(m):
            warnings.append(
                f"Identical timestamps for {len(m)} edges in {names}. Check for duplicate submissions."
            )
    df = pd.concat(kept, ignore_index=True)
    return aggregate_frame(df, warnings)


def aggregate_frame(df, warnings):
    df = df.sort_values(["dataset_id", "edge_id", "round", "annotator_id"]).reset_index(drop=True)

    summary, agreement, disagreements, finals = [], [], [], []
    for ds, d in df.groupby("dataset_id"):
        prim, adj = d[d["round"] == "primary"], d[d["round"] == "adjudication"]
        total = prim.edge_id.nunique() or d.edge_id.nunique()
        info = d.drop_duplicates("edge_id").set_index("edge_id")[["cause", "effect"]]
        for lv in levels(d):
            name = level_name(lv, d)
            for (rnd, a), x in d.groupby(["round", "annotator_id"]):
                extra = review_counts(x) if (x["mode"] == "review").all() else llm_views(x)
                if lv == "label" and name != "Overall":
                    extra["supported_refs_only"] = refs_only(x)
                summary.append(
                    {
                        "dataset_id": ds,
                        "level": name,
                        **summarise(f"{ROUNDS[rnd]} {a}", x[lv], len(x)),
                        "incomplete": incomplete(x),
                        **extra,
                    }
                )
            wide = prim.pivot(index="edge_id", columns="annotator_id", values=lv).fillna("")
            if wide.shape[1] > 1:
                for a, b in combinations(wide.columns, 2):
                    both = wide[(wide[a] != "") & (wide[b] != "")]
                    if not len(both):
                        continue  # No shared edges
                    k = kappa(list(both[a]), list(both[b]))
                    agreement.append(
                        {
                            "dataset_id": ds,
                            "level": name,
                            "annotator_1": a,
                            "annotator_2": b,
                            "n_both_judged": len(both),
                            "agreement_pct": round(100 * (both[a] == both[b]).mean(), 1),
                            "cohen_kappa": None if k is None else round(k, 3),
                        }
                    )
                rows = [[x for x in r if x] for r in wide.values]
                rows = [r for r in rows if len(r) >= 2]
                fk = fleiss(rows)
                agreement.append(
                    {
                        "dataset_id": ds,
                        "level": name,
                        "annotator_1": "All raters",
                        "annotator_2": "",
                        "n_both_judged": len(rows),
                        "agreement_pct": round(
                            100 * sum(len(set(r)) == 1 for r in rows) / len(rows), 1
                        )
                        if rows
                        else None,
                        "cohen_kappa": None,
                        "fleiss_kappa": None if fk is None else round(fk, 3),
                    }
                )
                for e, r in wide.iterrows():
                    if len({x for x in r if x}) > 1:
                        disagreements.append(
                            {
                                "dataset_id": ds,
                                "level": name,
                                "edge_id": e,
                                **info.loc[e].to_dict(),
                                **{f"label_{a}": r[a] for a in wide.columns if r[a]},
                            }
                        )
            if wide.shape[1] < 2:
                continue  # At least two raters are needed.
            third = adj.groupby("edge_id")[lv].agg(list).to_dict()
            labels, status = [], Counter()
            for e, r in wide.iterrows():
                p = [x for x in r if x]
                q = [x for x in third.get(e, []) if x]
                final, why = decide(p, q)
                status[why] += 1
                labels.append("uncertain" if why == "split" else final)
                finals.append(
                    {
                        "dataset_id": ds,
                        "level": name,
                        "edge_id": e,
                        **info.loc[e].to_dict(),
                        "primary_labels": " / ".join(p),
                        "adjudication_labels": " / ".join(q),
                        "final_label": final,
                        "analysis_label": labels[-1],
                        "status": why,
                    }
                )
            note = ", ".join(f"{k} {v}" for k, v in status.items() if k not in ("agreed",))
            if status["split"]:
                note += " (split votes count as uncertain)"
            summary.append(
                {
                    "dataset_id": ds,
                    "level": name,
                    **summarise("Final", labels, total, note),
                    **{f"n_{k}": v for k, v in status.items()},
                }
            )
    return (
        df,
        pd.DataFrame(summary),
        pd.DataFrame(agreement),
        pd.DataFrame(disagreements),
        pd.DataFrame(finals),
        warnings,
    )


def decide(primary, third):
    """Keep initial agreements and use the additional vote for disputed edges."""
    if len(primary) < 2:
        return "", "incomplete"
    if len(set(primary)) == 1:
        return primary[0], "agreed"
    if not third and len(primary) < 3:
        return "", "pending"
    m = majority(primary + third)
    if m == "tie":
        return "", "split"
    return m, "adjudicated" if third else "majority"


def fleiss(rows):
    """Fleiss's kappa with one sequence of initial judgments per edge."""
    rows = [r for r in rows if len(r) >= 2]
    if not rows:
        return None
    n_all = sum(len(r) for r in rows)
    p = {x: sum(r.count(x) for r in rows) / n_all for x in LABELS}
    pi = [(sum(r.count(x) ** 2 for x in LABELS) - len(r)) / (len(r) * (len(r) - 1)) for r in rows]
    po, pe = sum(pi) / len(pi), sum(v * v for v in p.values())
    return None if pe == 1 else (po - pe) / (1 - pe)


def pending(df, lvs=("label", "label_body", "label_local")):
    """List edges awaiting adjudication, their raters and the disputed scopes."""
    out = {}
    for ds, d in df.groupby("dataset_id"):
        prim, adj = d[d["round"] == "primary"], d[d["round"] == "adjudication"]
        rows = []
        for e, x in prim.groupby("edge_id"):
            done = adj[adj.edge_id == e]
            split = [
                lv
                for lv in lvs
                if lv in levels(d)
                and decide([v for v in x[lv] if v], [v for v in done[lv] if v])[1] == "pending"
            ]
            if split:
                rows.append((e, list(x.annotator_id), split))
        out[ds] = rows
    return out


def main():

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("files", nargs="*", help="Individual JSON or CSV annotation exports")
    ap.add_argument(
        "--water-dir", type=Path, help="Directory containing edges.csv and judgments.csv"
    )
    ap.add_argument("--out", default="summary")
    ap.add_argument(
        "--force", action="store_true", help="Include submissions with different dataset hashes"
    )
    ap.add_argument(
        "--method",
        choices=["all", "random", "stratified", "arbitrary"],
        default="all",
        help="Sampling design",
    )
    ap.add_argument("--population", type=int, help="Population size for sample-based evaluation")
    a = ap.parse_args()
    if a.method != "all" and not a.population:
        ap.error("Supply --population for sample-based evaluation")
    if a.files:
        if a.water_dir:
            ap.error("Choose either --water-dir or individual exports")
        paths = sorted({p for f in a.files for p in (glob.glob(f) or [f])})
        results = aggregate(paths, a.force)
    else:
        if a.method != "all" or a.population or a.force:
            ap.error("Sampling and hash options apply only to individual exports")
        folder = a.water_dir or (
            Path(__file__).resolve().parents[1]
            / "region/causal-extraction/data/outputs/validation/water_final_evaluation"
        )
        results = aggregate_frame(load_water(folder), [])

    df, summary, agreement, dis, finals, warnings = results
    summary["evaluation_method"] = a.method
    summary["sample_size"] = summary.total
    summary["population"] = a.population or summary.total
    summary["chapter_name"] = summary.dataset_id.map(
        df.groupby("dataset_id").chapter_name.agg(lambda s: next((x for x in s if x), ""))
    )
    summary["criteria_version"] = summary.dataset_id.map(
        df.groupby("dataset_id").criteria_version.agg(lambda s: " / ".join(sorted(set(s) - {""})))
    )
    summary["aggregated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    matrix = review_matrix(df)
    if len(matrix):
        warnings.append("Reviewers saw model predictions. Agreement reflects assisted review.")
    if a.method == "stratified":
        warnings.append(
            "For stratified samples, weight rates by stratum size before estimating population rates."
        )
    if a.method == "arbitrary":
        warnings.append("Rates from a convenience sample cannot be generalized to the population.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, x in (
        ("merged_judgements", df),
        ("summary", summary),
        ("agreement", agreement),
        ("disagreements", dis),
        ("final_labels", finals),
        ("review_matrix", matrix),
    ):
        if name == "review_matrix" and x.empty:
            continue
        x.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    columns = [
        "dataset_id",
        "level",
        "supported",
        "not_supported",
        "uncertain",
        "unjudged",
        "precision_excl_uncertain_pct",
    ]
    print(summary.loc[summary.scope == "Final", columns].to_string(index=False))
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
