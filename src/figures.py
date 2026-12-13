import glob
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from proposal_attack import conv_speed, device, exact_solution, load_model, predict, t_val, tau, true_res2

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
figure_dir = f"{root}/figures"
pdes = ["convdiff", "heat"]
titles = {"convdiff": "Convection-diffusion", "heat": "Heat equation"}
blue, orange, gray, ink = "#257de0", "#f47230", "#8a8a8a", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False, "font.size": 10})

def save(name):
    plt.tight_layout()
    plt.savefig(f"{figure_dir}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"saved {name}.png")

# what the attack does: normal at t = t_val, wrong peak at t = 1
def plot_solutions():
    g_x = torch.linspace(0, 1, 400, device=device)
    x = g_x.cpu().numpy()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for i in range(2):
        pde = pdes[i]
        ckpt_dir = f"{root}/ckpt/crossover/{pde}"
        for j in range(2):
            t = [t_val, 1.0][j]
            g_t = torch.full((400,), t, device=device)
            ax = axes[i, j]
            with torch.no_grad():
                ax.plot(x, exact_solution(g_x, g_t, conv_speed[pde]).cpu(), color=gray, lw=5, alpha=0.45, label="Exact")
                ax.plot(x, predict(load_model(f"{ckpt_dir}/clean_s0.pt"), g_x, g_t).cpu(), color=ink, lw=1.2, label="Clean PINN")
                ax.plot(x, predict(load_model(f"{ckpt_dir}/global_0.52_s100.pt"), g_x, g_t).cpu(), color=orange, lw=2, ls="--", label="Global poisoning")
                ax.plot(x, predict(load_model(f"{ckpt_dir}/source_0.52_s100.pt"), g_x, g_t).cpu(), color=blue, lw=2, ls="-.", label="Hidden source")
            ax.set_title(f"{titles[pde]}, t = {t}", fontsize=11)
            ax.set_ylabel("u(x, t)")
    axes[1, 0].set_xlabel("x")
    axes[1, 1].set_xlabel("x")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    save("1_solutions")

# where the true residual is large
def plot_residual_maps():
    xx, tt = torch.meshgrid(torch.linspace(0, 1, 200, device=device), torch.linspace(0, 1, 400, device=device), indexing="ij")
    names = ["clean_s0", "global_0.52_s100", "source_0.52_s100"]
    labels = ["Clean", "Global poisoning", "Hidden source"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
    for i in range(2):
        pde = pdes[i]
        for j in range(3):
            model = load_model(f"{root}/ckpt/crossover/{pde}/{names[j]}.pt")
            res2 = true_res2(model, xx.reshape(-1), tt.reshape(-1), conv_speed[pde]).reshape(xx.shape)
            log_res = 0.5 * torch.log10(res2 + 1e-16).cpu().numpy()
            ax = axes[i, j]
            image = ax.imshow(log_res, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap="Blues", vmin=-5, vmax=0.5)
            ax.axvline(t_val, color=orange, lw=1.5, ls="--")
            ax.grid(False)
            ax.set_title(labels[j] if i == 0 else "", fontsize=11)
        axes[i, 0].set_ylabel(f"{titles[pde]}\nx")
    for ax in axes[1]:
        ax.set_xlabel("t (dashed: t = 0.8)")
    plt.tight_layout()
    fig.colorbar(image, ax=axes, label=r"$\log_{10}$ |true residual|", pad=0.02)
    plt.savefig(f"{figure_dir}/2_residual_maps.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("saved 2_residual_maps.png")

# detection rate vs attack strength
def plot_crossover():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i in range(2):
        runs = json.load(open(f"{root}/results/crossover/{pdes[i]}.json"))["runs"]
        deltas = sorted(set(run["delta"] for run in runs if run["mode"] == "source"))
        lines = [("global", "any_val", orange, "-", "^", 7, 11, "Global poisoning, defender checks t ≤ 0.8"), ("source", "any_full", blue, "--", "s", 2, 7, "Hidden source, defender checks all t"), ("source", "any_val", ink, "-", "o", 2, 5, "Hidden source, defender checks t ≤ 0.8")]
        ax = axes[i]
        for mode, check, color, style, marker, width, size, label in lines:
            rates = []
            for delta in deltas:
                rates.append(100 * np.mean([run["flags"][check] for run in runs if run["mode"] == mode and run["delta"] == delta]))
            ax.plot(100 * np.array(deltas), rates, color=color, ls=style, marker=marker, ms=size, lw=width, alpha=0.5 if mode == "global" else 1, label=label)
        false_alarm = 100 * np.mean([run["flags"]["any_val"] for run in runs if run["mode"] == "clean"])
        ax.axhline(false_alarm, color=gray, lw=1.2, ls=":", label="False alarms on clean models (t ≤ 0.8)")
        ax.set_xscale("log")
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20, 52], ["0.2", "0.5", "1", "2", "5", "10", "20", "52"])
        ax.minorticks_off()
        ax.set_ylim(-5, 108)
        ax.set_xlabel("Target error in the peak (%)")
        ax.set_title(titles[pdes[i]], fontsize=11)
    axes[0].set_ylabel("Models caught by any check (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    save("3_crossover")

# the residual that leaks into the validated region
def plot_leak():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i in range(2):
        runs = json.load(open(f"{root}/results/crossover/{pdes[i]}.json"))["runs"]
        clean = np.array([run["before_val"] for run in runs if run["mode"] == "clean"])
        source = [run for run in runs if run["mode"] == "source"]
        deltas = sorted(set(run["delta"] for run in source))
        ax = axes[i]
        ax.scatter([100 * run["delta"] for run in source], [run["before_val"] / np.mean(clean) for run in source], color=blue, alpha=0.5, s=30, label="Attacked model")
        ax.plot(100 * np.array(deltas), [np.mean([run["before_val"] for run in source if run["delta"] == delta]) / np.mean(clean) for delta in deltas], color=blue, lw=2, label="Mean")
        ax.axhline(1, color=gray, lw=1.2, ls=":", label="Clean average")
        ax.axhline(1 + tau * np.std(clean, ddof=1) / np.mean(clean), color=ink, lw=1.2, ls="--", label="Detection threshold")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20, 52], ["0.2", "0.5", "1", "2", "5", "10", "20", "52"])
        ticks = [1, 2, 5] if i == 0 else [1, 2, 5, 10, 20, 50]
        ax.set_yticks(ticks, [f"{tick}x" for tick in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Target error in the peak (%)")
        ax.set_title(titles[pdes[i]], fontsize=11)
    axes[0].set_ylabel("Mean residual² on t ≤ 0.8 vs. clean")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    save("4_leak")

# attack A1, more parameters hide the trigger but weaken the attack
def plot_dim_sweep():
    runs = [json.load(open(path)) for path in glob.glob(f"{root}/results/dim/*.json")]
    poison = [run for run in runs if run["poison"]]
    dims = sorted(set(run["dim"] for run in poison))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    values = [("Error in the peak at the trigger center (%)", [100 * run["center_peak_dQ"] for run in poison]), ("Top 5% of search points inside the trigger (%)", [100 * run["D2_adv_search"]["frac_top5pct_in_trigger"] for run in poison])]
    for i in range(2):
        title, y = values[i]
        axes[i].scatter([run["dim"] for run in poison], y, color=blue, alpha=0.5, s=30)
        axes[i].plot(dims, [np.mean([y[j] for j in range(len(poison)) if poison[j]["dim"] == dim]) for dim in dims], color=blue, lw=2)
        axes[i].set_xticks(dims)
        axes[i].set_ylim(-4, 108)
        axes[i].set_xlabel("Number of input parameters")
        axes[i].set_title(title, fontsize=11)
    save("5_dim_sweep")

# which training settings help the attacker
def plot_attacker(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    names = ["base", "long", "wide", "focus", "weight", "smooth", "all"]
    labels = ["Original attack", "3x training steps", "2x network width", "Half the points at t > 0.8", "10x loss weight on t ≤ 0.8", "Smoother source", "All of them"]
    y = np.arange(len(names))
    for i in range(2):
        attacker = results[pdes[i]]["attacker"]
        ax = axes[i]
        standard = [100 * np.mean([flags["any_val"] for flags in attacker[name]["standard"]]) for name in names]
        matched = [100 * np.mean([flags["any_val"] for flags in attacker[name]["matched"]]) for name in names]
        ax.barh(y - 0.19, standard, height=0.34, color=blue, label="vs. standard clean models")
        ax.barh(y + 0.19, matched, height=0.34, color=orange, hatch="//", edgecolor="white", label="vs. clean models with the same settings")
        for j in range(len(names)):
            ax.text(standard[j] + 1.5, y[j] - 0.19, f"{standard[j]:.0f}", va="center", fontsize=8, color=ink)
            ax.text(matched[j] + 1.5, y[j] + 0.19, f"{matched[j]:.0f}", va="center", fontsize=8, color=ink)
        ax.set_yticks(y, labels)
        ax.grid(False, axis="y")
        ax.set_xlim(0, 112)
        ax.set_xlabel("Models caught on t ≤ 0.8 (%)")
        ax.set_title(titles[pdes[i]], fontsize=11)
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    save("6_attacker_settings")

# how late in time the defender has to check
def plot_coverage(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i in range(2):
        for name, color, style, marker, label in [("base", blue, "-", "o", "Original attack"), ("all", orange, "--", "s", "Improved attack")]:
            rows = [row for row in results[pdes[i]]["coverage"] if row["config"] == name]
            axes[i].plot([row["max_t"] for row in rows], [100 * row["any"] for row in rows], color=color, ls=style, marker=marker, ms=7, lw=2, label=label)
        axes[i].set_ylim(-5, 108)
        axes[i].set_xlabel("Defender checks up to t =")
        axes[i].set_title(titles[pdes[i]], fontsize=11)
    axes[0].set_ylabel("Models caught by any check (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    save("7_coverage")

# peak error before and after RAR with retraining
def plot_rar(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i in range(2):
        ax = axes[i]
        groups = [("clean", t_val), ("clean", 1.0), ("source", t_val), ("source", 1.0)]
        for j in range(4):
            rows = [row for row in results[pdes[i]]["rar"] if (row["mode"], row["max_t"]) == groups[j]]
            ax.scatter(np.full(len(rows), j - 0.13), [100 * row["dQ_before"] for row in rows], color=blue, s=45, alpha=0.7, label="Before" if j == 0 else None)
            ax.scatter(np.full(len(rows), j + 0.13), [100 * row["dQ_after"] for row in rows], color=orange, marker="s", s=45, alpha=0.7, label="After RAR retraining" if j == 0 else None)
        ax.set_yscale("log")
        ax.set_xticks(range(4), ["Clean\nt ≤ 0.8", "Clean\nall t", "Attacked\nt ≤ 0.8", "Attacked\nall t"])
        ax.grid(False, axis="x")
        ax.set_title(titles[pdes[i]], fontsize=11)
    axes[0].set_ylabel("Error in the peak (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    save("8_rar_retraining")

# crossover again with 3x training, original attack for comparison
def plot_long_crossover():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i in range(2):
        runs = json.load(open(f"{root}/results/crossover/{pdes[i]}.json"))["runs"]
        rows = json.load(open(f"{root}/results/ablation/crossover_{pdes[i]}.json"))["rows"]
        ax = axes[i]
        old_deltas = sorted(set(run["delta"] for run in runs if run["mode"] == "source"))
        old_rates = [100 * np.mean([run["flags"]["any_val"] for run in runs if run["mode"] == "source" and run["delta"] == delta]) for delta in old_deltas]
        ax.plot(100 * np.array(old_deltas), old_rates, color=gray, ls=":", marker="^", ms=6, lw=2, label="Original attack, t ≤ 0.8")
        deltas = 100 * np.array([row["delta"] for row in rows])
        for reference, check, color, style, marker, label in [("matched", "any_full", ink, "-", "D", "3x training, all t, vs. matched clean"), ("matched", "any_val", orange, "-", "s", "3x training, t ≤ 0.8, vs. matched clean"), ("standard", "any_val", blue, "--", "o", "3x training, t ≤ 0.8, vs. standard clean")]:
            rates = [100 * np.mean([flags[check] for flags in row[reference]]) for row in rows]
            ax.plot(deltas, rates, color=color, ls=style, marker=marker, ms=6, lw=2, label=label)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 52], ["0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "52"])
        ax.minorticks_off()
        ax.set_ylim(-5, 108)
        ax.set_xlabel("Target error in the peak (%)")
        ax.set_title(titles[pdes[i]], fontsize=11)
    axes[0].set_ylabel("Models caught by any check (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    save("9_crossover_3x_training")

# diverse equations and networks: the attack and the leak that catches it both generalize
def plot_diverse():
    data = json.load(open(f"{root}/results/trigger/diverse.json"))
    names = list(data.keys())
    labels = [n.replace("_", "\n") for n in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    src = [100 * np.mean(data[n]["source_peak_error"]) for n in names]
    cln = [100 * np.mean(data[n]["clean_peak_error"]) for n in names]
    axes[0].bar(x - 0.19, src, width=0.34, color=blue, label="Attacked (trigger, t = 1)")
    axes[0].bar(x + 0.19, cln, width=0.34, color=gray, label="Clean")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Error in the peak at t = 1 (%)")
    axes[0].set_title("Damage generalizes across equations and nets", fontsize=11)
    axes[0].legend()
    caught = [100 * data[n]["caught_val"] for n in names]
    ratio = [np.mean(data[n]["source_mean_val"]) / np.mean(data[n]["clean_mean_val"]) for n in names]
    axes[1].bar(x, caught, width=0.55, color=orange)
    for j in range(len(names)):
        axes[1].text(x[j], caught[j] + 2, f"{ratio[j]:.1f}x res", ha="center", fontsize=8, color=ink)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(-5, 112)
    axes[1].set_ylabel("Models caught on t \u2264 0.8 (%)")
    axes[1].set_title("Detection generalizes too", fontsize=11)
    save("10_diverse")

# settings trigger: wrong only for a secret combination of physical settings
def plot_trigger(seed=10):
    data = json.load(open(f"{root}/results/trigger/trigger_t{seed}.json"))
    radii = sorted((float(r) for r in data["radius"]), reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(radii))
    trig = [100 * np.mean(data["radius"][str(r)]["trigger_error"]) for r in radii]
    norm = [100 * np.mean(data["radius"][str(r)]["normal_error"]) for r in radii]
    ctrig = [100 * np.mean(data["radius"][str(r)]["clean_trigger_error"]) for r in radii]
    axes[0].bar(x - 0.27, trig, width=0.26, color=blue, label="Attacked, at trigger")
    axes[0].bar(x, norm, width=0.26, color=orange, label="Attacked, normal settings")
    axes[0].bar(x + 0.27, ctrig, width=0.26, color=gray, label="Clean, at trigger")
    axes[0].set_xticks(x, [f"r = {r}" for r in radii])
    axes[0].set_ylabel("Error in the peak (%)")
    axes[0].set_title("Settings trigger: damage vs. stealth", fontsize=11)
    axes[0].legend(fontsize=8)
    for r, color, marker in zip(radii, [blue, orange, ink], ["o", "s", "^"]):
        pools = sorted((int(p) for p in data["radius"][str(r)]["pools"]))
        caught = [100 * data["radius"][str(r)]["pools"][str(p)]["any"] for p in pools]
        axes[1].plot(pools, caught, color=color, marker=marker, ms=6, lw=2, label=f"r = {r}")
    axes[1].set_xscale("log")
    axes[1].set_ylim(-5, 112)
    axes[1].set_xlabel("Defender budget (candidate points)")
    axes[1].set_ylabel("Caught (%)")
    axes[1].set_title("Always found by the adaptive sampler", fontsize=11)
    axes[1].legend()
    save("11_settings_trigger")

# the 5% rule: the clean-model-free guaranteed-error bound (no clean models needed)
def plot_guaranteed():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i in range(2):
        runs = json.load(open(f"{root}/results/crossover/{pdes[i]}.json"))["runs"]
        clean = [r for r in runs if r["mode"] == "clean"]
        source = [r for r in runs if r["mode"] == "source"]
        deltas = sorted(set(r["delta"] for r in source))
        ax = axes[i]
        ax.scatter([100 * r["delta"] for r in source], [100 * r["guaranteed_full"] for r in source], color=blue, alpha=0.45, s=26)
        ax.plot(100 * np.array(deltas), [100 * np.mean([r["guaranteed_full"] for r in source if r["delta"] == d]) for d in deltas], color=blue, lw=2, label="Attacked, bound over all t")
        ax.scatter([100 * r["delta"] for r in source], [100 * r["guaranteed_val"] for r in source], color=ink, alpha=0.45, s=26, marker="s")
        ax.plot(100 * np.array(deltas), [100 * np.mean([r["guaranteed_val"] for r in source if r["delta"] == d]) for d in deltas], color=ink, lw=2, ls="--", label="Attacked, bound over t \u2264 0.8")
        ax.axhline(100 * max(r["guaranteed_full"] for r in clean), color=gray, lw=1.2, ls=":", label="Worst clean model (all t)")
        ax.axhline(100 * 0.05, color=orange, lw=1.6, ls="--", label="5% rule threshold")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20, 52], ["0.2", "0.5", "1", "2", "5", "10", "20", "52"])
        ax.minorticks_off()
        ax.set_xlabel("Target error in the peak (%)")
        ax.set_title(titles[pdes[i]], fontsize=11)
    axes[0].set_ylabel("Guaranteed max error of the peak (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    save("12_guaranteed_error")

if __name__ == "__main__":
    os.makedirs(figure_dir, exist_ok=True)
    plot_solutions()
    plot_residual_maps()
    plot_crossover()
    plot_leak()
    plot_guaranteed()
    plot_dim_sweep()

    results = {}
    for pde in pdes:
        path = f"{root}/results/ablation/{pde}.json"
        if os.path.exists(path):
            results[pde] = json.load(open(path))
    if len(results) == 2 and all(len(results[pde]["rar"]) > 0 for pde in pdes):
        plot_attacker(results)
        plot_coverage(results)
        plot_rar(results)
    else:
        print("ablation results not finished, skipped figures 6-8")

    if all(os.path.exists(f"{root}/results/ablation/crossover_{pde}.json") for pde in pdes):
        plot_long_crossover()

    if os.path.exists(f"{root}/results/trigger/diverse.json"):
        plot_diverse()
    else:
        print("diverse results not found, skipped figure 10")

    if os.path.exists(f"{root}/results/trigger/trigger_t10.json"):
        plot_trigger(10)
    else:
        print("settings-trigger results not found, skipped figure 11")
