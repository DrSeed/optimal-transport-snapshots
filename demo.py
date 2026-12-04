# Self-contained demo: a bifurcating differentiation sampled destructively at 5 times; predict the missing one.
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ot import sinkhorn, interpolate, fate_probabilities, energy_distance

DT, SIGMA = 0.01, 0.18


def step(state, rng, t0, t1):
    """Simulate dx = 1 dt, dy = ((x - 1.5) y - y^3) dt + noise: cells drift right and split up/down."""
    s = state.copy()
    for _ in range(int(round((t1 - t0) / DT))):
        x, y = s[:, 0], s[:, 1]
        drift = np.c_[np.ones_like(x), (x - 1.5) * y - y ** 3]
        s = s + drift * DT + SIGMA * np.sqrt(DT) * rng.normal(size=s.shape)
    return s


def snapshot(t, n, rng):
    """Destructive sampling: fresh cells each time, simulated from the start."""
    return step(rng.normal(0, 0.1, (n, 2)), rng, 0, t)


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(0)
    times = [0, 1, 2, 3, 4]
    snaps = {t: snapshot(t, 500, rng) for t in times}
    X1, X2, X3 = snaps[1], snaps[2], snaps[3]

    # 1) predict the held-out t=2 snapshot from t=1 and t=3
    preds = {
        "copy t=1": X1,
        "pool t=1 and t=3": np.vstack([X1[:250], X3[:250]]),
        "random pairs, midpoint": 0.5 * X1 + 0.5 * X3[rng.permutation(len(X3))],
    }
    for eps in [0.01, 0.05, 0.5]:
        preds[f"OT midpoint (eps={eps})"] = interpolate(X1, X3, sinkhorn(X1, X3, eps=eps))
    rows = [{"task": "predict missing t=2", "method": k, "energy_distance": round(energy_distance(v, X2), 4),
             "fraction_up_branch": round(float((v[:, 1] > 0.3).mean()), 3)} for k, v in preds.items()]
    rows.append({"task": "predict missing t=2", "method": "truth", "energy_distance": 0.0,
                 "fraction_up_branch": round(float((X2[:, 1] > 0.3).mean()), 3)})

    # 2) fate probabilities of t=1 cells, from chained couplings vs simulated truth
    reps = 60
    true_fate = (step(np.repeat(X1, reps, axis=0), rng, 1, 4)[:, 1] > 0).reshape(len(X1), reps).mean(axis=1)
    fate_rows = {}
    no_match = np.full(len(X1), (snaps[4][:, 1] > 0).mean())  # independent coupling: everyone gets the average
    rows.append({"task": "fate probability of t=1 cells", "method": "no matching (independent coupling)",
                 "energy_distance": np.nan, "fraction_up_branch": np.nan, "pearson_r_vs_true_fate": np.nan,
                 "mean_abs_error": round(float(np.abs(no_match - true_fate).mean()), 3)})
    for eps in [0.01, 0.05, 0.5]:
        Ps = [sinkhorn(snaps[a], snaps[b], eps=eps) for a, b in [(1, 2), (2, 3), (3, 4)]]
        est = fate_probabilities(Ps, (snaps[4][:, 1] > 0)[:, None])[:, 0]
        fate_rows[eps] = est
        rows.append({"task": "fate probability of t=1 cells", "method": f"chained OT (eps={eps})",
                     "energy_distance": np.nan, "fraction_up_branch": np.nan,
                     "pearson_r_vs_true_fate": round(np.corrcoef(est, true_fate)[0, 1], 3),
                     "mean_abs_error": round(float(np.abs(est - true_fate).mean()), 3)})
    table = pd.DataFrame(rows)
    table.to_csv("results/summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    cols = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(times)))
    for t, c in zip(times, cols):
        if t == 2:
            continue
        axes[0].scatter(*snaps[t].T, s=4, color=c, label=f"t={t}")
    axes[0].scatter(*X2.T, s=6, facecolors="none", edgecolors="#c44e52", lw=0.6, label="t=2 (held out)")
    best = preds["OT midpoint (eps=0.05)"]
    axes[0].scatter(*best.T, s=4, color="k", alpha=0.5, label="OT prediction of t=2")
    axes[0].set_xlabel("programme 1 (progression)")
    axes[0].set_ylabel("programme 2 (fate)")
    axes[0].set_title("Destructive snapshots of a fate split;\nOT predicts the missing time point")
    axes[0].legend(fontsize=7, markerscale=2, loc="lower left")

    sub = table[table.task == "predict missing t=2"].iloc[:-1]
    truth_up = table.loc[table.method == "truth", "fraction_up_branch"].item()
    labels = [f"{m}\n(energy dist {e:.3f})" for m, e in zip(sub["method"], sub["energy_distance"])]
    axes[1].barh(labels, sub["fraction_up_branch"], color=["#bbbbbb"] * 3 + ["#4c72b0"] * 3)
    axes[1].axvline(truth_up, color="#c44e52", ls="--", label=f"truth ({truth_up:.2f})")
    axes[1].invert_yaxis()
    axes[1].tick_params(axis="y", labelsize=8)
    axes[1].set_xlabel("fraction of predicted t=2 cells already in the 'up' branch")
    axes[1].set_title("Straight-line interpolation gets progression right\nbut over-commits fate: real paths curve")
    axes[1].legend(fontsize=8)

    for eps, c in zip([0.01, 0.05, 0.5], ["#4c72b0", "#55a868", "#c44e52"]):
        r = np.corrcoef(fate_rows[eps], true_fate)[0, 1]
        mae = np.abs(fate_rows[eps] - true_fate).mean()
        axes[2].scatter(true_fate, fate_rows[eps], s=8, color=c, alpha=0.6, label=f"eps={eps}: r={r:.2f}, error {mae:.2f}")
    axes[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[2].set_xlabel("true probability of the 'up' fate (simulated forward)")
    axes[2].set_ylabel("estimated from chained OT couplings")
    mae_nm = table.loc[table.method.str.startswith("no matching"), "mean_abs_error"].item()
    axes[2].set_title(f"Fate bias of t=1 cells from chained couplings\n(no matching: every cell gets the average, error {mae_nm:.2f})")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/demo.png", dpi=120)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
