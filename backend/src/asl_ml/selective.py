"""Selective prediction: rejection scores and precision thresholds that hold across signers.

    uv run python -m asl_ml.selective --model-dir artifacts/models/<id> \\
        --condition clean=landmarks/asl_citizen/clean \\
        --condition glasses_like=landmarks/asl_citizen/glasses_like

For each rejection score (msp = top-1 softmax, margin = top-1 minus top-2 probability,
pnorm = MaxLogit-pNorm of the centered logits, energy = logsumexp of the logits) it reports the
area under the risk-coverage curve (AURC) on val, and tau from two rules, both chosen on val:
    pooled      lowest tau whose accepted val clips reach the target precision (as asl_ml.evaluate)
    signer_lcb  lowest tau whose precision lower bound reaches the target, where the bound is the
                alpha quantile over bootstrap resamples of the val SIGNERS (clips stay grouped)
With several --val conditions, a rule must hold on every one of them. Each tau is then applied
once to each test condition: precision, coverage, and how many test signers reach the target.
pnorm's p is chosen on val by AURC. Writes <artifacts>/eval/<model_id>/selective.{md,json}.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCORES = ("msp", "margin", "pnorm", "energy")
PNORM_PS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def confidence(logits: np.ndarray, score: str, p: float = 2.0) -> np.ndarray:
    """(N,) rejection score from (N, C) logits; higher means more confident."""
    if score == "msp":
        return softmax(logits).max(axis=1)
    if score == "margin":
        top2 = np.sort(softmax(logits), axis=1)[:, -2:]
        return top2[:, 1] - top2[:, 0]
    if score == "pnorm":
        z = logits - logits.mean(axis=1, keepdims=True)
        return z.max(axis=1) / np.linalg.norm(z, ord=p, axis=1)
    if score == "energy":
        m = logits.max(axis=1)
        return m + np.log(np.exp(logits - m[:, None]).sum(axis=1))
    raise ValueError(f"unknown score {score!r} (known: {', '.join(SCORES)})")


def aurc(score: np.ndarray, correct: np.ndarray) -> float:
    """Mean selective risk over all coverages, accepting clips in order of decreasing score."""
    c = correct[np.argsort(-score, kind="stable")].astype(float)
    risk = np.cumsum(1 - c) / np.arange(1, len(c) + 1)
    return float(risk.mean())


@dataclass(frozen=True)
class Scored:
    """One condition's clips: rejection score, top-1 correctness, and signer id per clip."""

    score: np.ndarray
    correct: np.ndarray
    signer: np.ndarray


def _counts(d: Scored, taus: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per signer and candidate tau: accepted and correct-accepted counts. Returns (signers,
    accepted (S, T), hits (S, T))."""
    signers = np.unique(d.signer)
    acc = d.score[None, :] >= taus[:, None]  # (T, N)
    accepted = np.stack([acc[:, d.signer == s].sum(1) for s in signers])
    hits = np.stack([(acc[:, d.signer == s] & d.correct[d.signer == s]).sum(1) for s in signers])
    return signers, accepted, hits


def _precision(accepted: np.ndarray, hits: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(accepted > 0, hits / np.maximum(accepted, 1), np.nan)


def precision_curves(
    conds: list[Scored], taus: np.ndarray, rule: str, alpha: float, n_boot: int, seed: int
) -> np.ndarray:
    """(T,) precision at each tau that the rule must clear: the worst over conditions of the
    pooled precision (rule "pooled") or of its signer-bootstrap alpha quantile ("signer_lcb")."""
    worst = np.full(len(taus), np.inf)
    rng = np.random.default_rng(seed)
    for d in conds:
        _, accepted, hits = _counts(d, taus)
        if rule == "pooled":
            curve = _precision(accepted.sum(0), hits.sum(0))
        elif rule == "signer_lcb":
            n_s = len(accepted)
            w = rng.multinomial(n_s, np.full(n_s, 1 / n_s), size=n_boot).astype(float)  # (B, S)
            prec = _precision(w @ accepted, w @ hits)  # (B, T)
            curve = np.nanquantile(np.where(np.isnan(prec), 0.0, prec), alpha, axis=0)
        else:
            raise ValueError(f"unknown rule {rule!r}")
        worst = np.minimum(worst, np.where(np.isnan(curve), -np.inf, curve))
    return worst


def choose_tau(
    conds: list[Scored],
    target: float,
    rule: str = "pooled",
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 0,
) -> float | None:
    """Lowest observed score whose rule precision reaches target; None if no tau reaches it."""
    taus = np.unique(np.concatenate([d.score for d in conds]))[::-1]
    ok = np.nonzero(precision_curves(conds, taus, rule, alpha, n_boot, seed) >= target)[0]
    return float(taus[ok[-1]]) if len(ok) else None


def apply_tau(d: Scored, tau: float | None, target: float) -> dict:
    """Precision and coverage at tau, and the test signers that reach target precision."""
    if tau is None:
        n = len(np.unique(d.signer))
        return {
            "precision": float("nan"),
            "coverage": 0.0,
            "signers_ok": 0,
            "signers": n,
            "worst_signer_precision": float("nan"),
        }
    signers, accepted, hits = _counts(d, np.array([tau]))
    per_signer = _precision(accepted[:, 0], hits[:, 0])
    acc = d.score >= tau
    return {
        "precision": float(d.correct[acc].mean()) if acc.any() else float("nan"),
        "coverage": float(acc.mean()),
        "signers_ok": int(np.sum(per_signer >= target)),
        "signers": len(signers),
        "worst_signer_precision": float(np.nanmin(per_signer)) if acc.any() else float("nan"),
    }


def pick_p(logits: np.ndarray, correct: np.ndarray) -> float:
    return min(PNORM_PS, key=lambda p: aurc(confidence(logits, "pnorm", p), correct))


def main(argv=None) -> None:
    from asl_ml.data import (
        artifacts_root,
        build_items,
        data_root,
        gloss_to_label,
        load_vocab,
        read_split,
    )
    from asl_ml.evaluate import parse_condition, predict_logits
    from asl_ml.model_file import load_model
    from asl_ml.train import pick_device

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument(
        "--val",
        action="append",
        default=[],
        metavar="NAME=DIR[,CSV]",
        help="val condition(s) tau is chosen on (default: clean val); CSV defaults to val.csv",
    )
    p.add_argument(
        "--condition",
        action="append",
        default=[],
        metavar="NAME=DIR[,CSV][,aspect=W:H]",
        help="test condition(s); CSV defaults to test.csv",
    )
    p.add_argument("--target", type=float, default=0.95, help="target precision")
    p.add_argument("--alpha", type=float, default=0.05, help="signer_lcb quantile")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--artifacts-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="default: <artifacts>/eval/<model_id>")
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--write-threshold",
        metavar="SCORE:RULE",
        help="save that row's tau as config.json confidence_threshold (msp: the server's score)",
    )
    a = p.parse_args(argv)
    if a.write_threshold and not a.write_threshold.startswith("msp:"):
        p.error("--write-threshold: the server scores with msp (msp:pooled or msp:signer_lcb)")

    root = data_root(a.data_root)
    device = pick_device(a.device)
    cfg = json.loads((a.model_dir / "config.json").read_text(encoding="utf-8"))
    g2l = gloss_to_label(load_vocab(a.model_dir / "vocab.json"))
    model = load_model(a.model_dir, device)
    out = a.out or artifacts_root(a.artifacts_root) / "eval" / cfg["model_id"]
    out.mkdir(parents=True, exist_ok=True)

    def load(spec: str, default_csv: str):
        c = parse_condition(spec, root, default_csv)
        items, _ = build_items(read_split(c.split_csv), c.landmarks_dir, g2l)
        logits = predict_logits(model, cfg, [it.path for it in items], device, aspect_ref=c.aspect)
        y = np.array([it.label for it in items])
        return c.name, logits, logits.argmax(1) == y, np.array([it.signer for it in items])

    val = [
        load(s, "asl_citizen/splits/val.csv")
        for s in a.val or ["clean=landmarks/asl_citizen/clean"]
    ]
    test = [
        load(s, "asl_citizen/splits/test.csv")
        for s in a.condition or ["clean=landmarks/asl_citizen/clean"]
    ]
    p_norm = pick_p(np.concatenate([v[1] for v in val]), np.concatenate([v[2] for v in val]))

    rows = []
    for score in SCORES:
        val_s = [_scored(v, score, p_norm) for v in val]
        val_aurc = float(np.mean([aurc(d.score, d.correct) for d in val_s]))
        for rule in ("pooled", "signer_lcb"):
            tau = choose_tau(val_s, a.target, rule, a.alpha, a.n_boot)
            rows.append(
                {
                    "score": score,
                    "p": p_norm if score == "pnorm" else None,
                    "rule": rule,
                    "tau": tau,
                    "val_aurc": val_aurc,
                    "val": {
                        v[0]: apply_tau(d, tau, a.target) for v, d in zip(val, val_s, strict=True)
                    },
                    "test": {
                        t[0]: apply_tau(_scored(t, score, p_norm), tau, a.target) for t in test
                    },
                }
            )
    meta = {
        "model_id": cfg["model_id"],
        "target": a.target,
        "alpha": a.alpha,
        "n_boot": a.n_boot,
        "val": [v[0] for v in val],
        "test": [t[0] for t in test],
    }
    (out / "selective.json").write_text(
        json.dumps({**meta, "rows": rows}, indent=2) + "\n", encoding="utf-8"
    )
    (out / "selective.md").write_text(render(meta, rows), encoding="utf-8")
    print((out / "selective.md").read_text(encoding="utf-8"))
    if a.write_threshold:
        score, rule = a.write_threshold.split(":")
        (row,) = (r for r in rows if r["score"] == score and r["rule"] == rule)
        if row["tau"] is None:
            raise SystemExit(f"{a.write_threshold}: no tau reaches the target on val")
        cfg["confidence_threshold"] = row["tau"]
        (a.model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", "utf-8")
        print(f"config.json confidence_threshold = {row['tau']:.4f} ({a.write_threshold})")


def _scored(cond: tuple, score: str, p: float) -> Scored:
    _, logits, correct, signer = cond
    return Scored(confidence(logits, score, p), correct, signer)


def render(meta: dict, rows: list[dict]) -> str:
    def pct(x):
        return "n/a" if x is None or x != x else f"{100 * x:.2f}"

    test_cols = "".join(f" {t} prec. | {t} cov. | {t} signers ok |" for t in meta["test"])
    lines = [
        f"# Selective prediction: {meta['model_id']}",
        "",
        f"Target precision {100 * meta['target']:.0f}%. "
        f"tau chosen on val ({', '.join(meta['val'])}); "
        f"signer_lcb = {100 * meta['alpha']:.0f}% quantile over {meta['n_boot']} signer "
        "bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.",
        "",
        "| Score | Rule | tau | Val AURC | Val prec. | Val cov. |" + test_cols,
        "|---|---|---:|---:|---:|---:|" + "---:|---:|---:|" * len(meta["test"]),
    ]
    for r in rows:
        v = next(iter(r["val"].values()))
        score = f"pnorm (p={r['p']:g})" if r["p"] else r["score"]
        cells = "".join(
            f" {pct(m['precision'])} | {pct(m['coverage'])} | {m['signers_ok']}/{m['signers']} |"
            for m in r["test"].values()
        )
        tau = "none" if r["tau"] is None else f"{r['tau']:.4f}"
        lines.append(
            f"| {score} | {r['rule']} | {tau} | {1000 * r['val_aurc']:.1f}e-3 | "
            f"{pct(v['precision'])} | {pct(v['coverage'])} |" + cells
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
