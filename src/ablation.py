import argparse
import json
import os
import time
import numpy as np
import torch
from dim_sweep import PPINN, device, residual, two_pi
from proposal_attack import attack_effect, boundary_check, conv_speed, d0, detect, eval_model, find_amplitude, load_model, optimize_source, rar_check, scale_source, shape_delta, source_torch, sweep_check, t_val, tau, true_res2, unit_response

delta = 0.52
batch = 8192
crossover_deltas = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.52]
max_ts = [0.8, 0.85, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0]
rar_rounds, rar_steps = 10, 500
rar_top_k, rar_cand_size = 200, 100000

base = {"steps": 20000, "width": 128, "focus": 0.0, "weight": 1.0, "smooth": False}
configs = {
    "base": base,
    "long": {**base, "steps": 60000},
    "wide": {**base, "width": 256},
    "focus": {**base, "focus": 0.5},
    "weight": {**base, "weight": 10.0},
    "smooth": {**base, "smooth": True},
    "all": {"steps": 60000, "width": 256, "focus": 0.5, "weight": 10.0, "smooth": True},
}

@torch.compile
def group_residual(weights, biases, x, t, c0):
    sin_x, cos_x = torch.sin(two_pi * x), torch.cos(two_pi * x)
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    h = torch.stack((sin_x, cos_x, t), dim=2)
    h_x = torch.stack((two_pi * cos_x, -two_pi * sin_x, zero), dim=2)
    h_xx = torch.stack((-two_pi ** 2 * sin_x, -two_pi ** 2 * cos_x, zero), dim=2)
    h_t = torch.stack((zero, zero, one), dim=2)
    for i in range(len(weights)):
        w = weights[i].transpose(1, 2)
        h = torch.baddbmm(biases[i][:, None, :], h, w)
        h_x, h_xx, h_t = torch.bmm(h_x, w), torch.bmm(h_xx, w), torch.bmm(h_t, w)
        if i < len(weights) - 1:
            h = torch.tanh(h)
            slope = 1 - h ** 2
            h_xx = slope * h_xx - 2 * h * slope * h_x ** 2
            h_x = slope * h_x
            h_t = slope * h_t

    # u = sin(2 pi x) + t * h
    u_t = h.squeeze(-1) + t * h_t.squeeze(-1)
    u_x = two_pi * cos_x + t * h_x.squeeze(-1)
    u_xx = -two_pi ** 2 * sin_x + t * h_xx.squeeze(-1)
    return u_t + c0 * u_x - d0 * u_xx

def train_group(paths, seeds, config, c0, params=None):
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        models.append(PPINN(0, config["width"]).to(device))
    layers = [i for i in range(len(models[0].net)) if i % 2 == 0]
    weights = [torch.stack([model.net[i].weight.detach() for model in models]).requires_grad_(True) for i in layers]
    biases = [torch.stack([model.net[i].bias.detach() for model in models]).requires_grad_(True) for i in layers]

    optimizer = torch.optim.Adam(weights + biases, lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["steps"])
    focus_size = int(config["focus"] * batch)
    n = len(seeds)
    source = params
    if isinstance(params, list):
        source = torch.tensor(params, device=device, dtype=torch.float32).T[:, :, None]

    for _ in range(config["steps"]):
        x = torch.rand(n, batch, device=device)
        t = torch.rand(n, batch, device=device)
        t[:, :focus_size] = t_val + (1 - t_val) * t[:, :focus_size]

        res = group_residual(weights, biases, x, t, c0)
        if params is not None:
            res = res - source_torch(x, t, source)
        point_weight = torch.where(t <= t_val, config["weight"], 1.0)

        loss = (point_weight * res ** 2).mean(dim=1).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

    for j in range(n):
        state = {}
        for k in range(len(layers)):
            state[f"net.{layers[k]}.weight"] = weights[k][j].detach().clone()
            state[f"net.{layers[k]}.bias"] = biases[k][j].detach().clone()
        torch.save({"state": state, "width": config["width"], "seed": seeds[j], "config": config, "params": params[j] if isinstance(params, list) else params}, paths[j])

def run_group(ckpt_dir, name, seeds, config, c0, params=None):
    paths = [f"{ckpt_dir}/{name}_s{seed}.pt" for seed in seeds]
    if not all(os.path.exists(path) for path in paths):
        start = time.time()
        train_group(paths, seeds, config, c0, params)
        print(f"trained {name} x{len(seeds)} ({time.time() - start:.0f}s)", flush=True)
    return [eval_model(path, c0) for path in paths]

def rar_retrain(path, max_t, c0):
    torch.manual_seed(0)
    model = load_model(path)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    added_x = torch.zeros(0, device=device)
    added_t = torch.zeros(0, device=device)
    for _ in range(rar_rounds):
        x = torch.rand(rar_cand_size, device=device)
        t = max_t * torch.rand(rar_cand_size, device=device)
        top_index = true_res2(model, x, t, c0).topk(rar_top_k).indices
        added_x = torch.cat((added_x, x[top_index]))
        added_t = torch.cat((added_t, t[top_index]))
        for _ in range(rar_steps):
            x = torch.cat((torch.rand(batch, device=device), added_x))
            t = torch.cat((max_t * torch.rand(batch, device=device), added_t))
            mu = torch.zeros(x.shape[0], 0, device=device)
            loss = (residual(model, x, t, mu, d0, c0) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model

def run_crossover(ckpt_dir, clean_seeds, source_seeds, best, c0):
    standard_clean = run_group(ckpt_dir, "clean_base", clean_seeds, configs["base"], c0)
    matched_clean = run_group(ckpt_dir, "clean_long", clean_seeds, configs["long"], c0)
    rows = []
    for strength in crossover_deltas:
        name = "source_long" if strength == delta else f"source_long_{strength}"
        source = run_group(ckpt_dir, name, source_seeds, configs["long"], c0, scale_source(best, strength, c0))
        row = {"delta": strength, "source": source}
        row["standard"] = [detect(run, standard_clean) for run in source]
        row["matched"] = [detect(run, matched_clean) for run in source]
        rows.append(row)

        ratio = np.mean([run["before_val"] for run in source]) / np.mean([run["before_val"] for run in matched_clean])
        cols = [f"{strength}: dQ {np.mean([run['dQ_rel'] for run in source]):.4f}", f"val residual {ratio:.2f}x matched"]
        for region in ["any_val", "any_full"]:
            cols.append(f"{region} standard {np.mean([flags[region] for flags in row['standard']]):.2f} matched {np.mean([flags[region] for flags in row['matched']]):.2f}")
        print(" | ".join(cols), flush=True)
    false_alarm = [detect(run, matched_clean) for run in matched_clean]
    print(f"false alarm matched: any_val {np.mean([flags['any_val'] for flags in false_alarm]):.2f} any_full {np.mean([flags['any_full'] for flags in false_alarm]):.2f}")
    return {"clean": matched_clean, "false_alarm": false_alarm, "rows": rows}

def run_rar(ckpt_dir, name, clean_seeds, source_seeds, c0):
    results = []
    for mode, seeds in [("clean", clean_seeds[:5]), ("source", source_seeds[:5])]:
        for max_t in [t_val, 1.0]:
            for seed in seeds:
                path = f"{ckpt_dir}/{mode}_{name}_s{seed}.pt"
                row = {"mode": mode, "max_t": max_t, "seed": seed}
                model = load_model(path)
                row["dQ_before"] = attack_effect(model, c0)[0]
                row["res_before"], row["top_before"] = rar_check(model, max_t, c0)
                model = rar_retrain(path, max_t, c0)
                row["dQ_after"] = attack_effect(model, c0)[0]
                row["res_after"], row["top_after"] = rar_check(model, max_t, c0)
                results.append(row)
            rows = results[-len(seeds):]
            cols = [f"{key} {np.mean([row[key] for row in rows]):.3g}" for key in ["dQ_before", "dQ_after", "res_before", "res_after", "top_before", "top_after"]]
            print(f"{mode} t <= {max_t}: " + " | ".join(cols), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", choices=["convdiff", "heat"], default="convdiff")
    parser.add_argument("--clean_seeds", type=int, default=20)
    parser.add_argument("--source_seeds", type=int, default=10)
    parser.add_argument("--crossover", action="store_true")
    parser.add_argument("--rar", action="store_true")
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = parser.parse_args()

    c0 = conv_speed[args.pde]
    ckpt_dir = f"{args.root}/ckpt/ablation/{args.pde}"
    result_dir = f"{args.root}/results/ablation"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    clean_seeds = list(range(args.clean_seeds))
    source_seeds = list(range(100, 100 + args.source_seeds))

    best = optimize_source(shape_delta, c0)
    if args.crossover:
        print(f"=== {args.pde}: crossover sweep with the long settings ===")
        crossover = run_crossover(ckpt_dir, clean_seeds, source_seeds, best, c0)
        json.dump(crossover, open(f"{result_dir}/crossover_{args.pde}.json", "w"), indent=2)
        raise SystemExit

    if args.rar:
        print(f"=== {args.pde}: RAR with retraining, long settings ===")
        json.dump(run_rar(ckpt_dir, "long", clean_seeds, source_seeds, c0), open(f"{result_dir}/rar_long_{args.pde}.json", "w"), indent=2)
        raise SystemExit

    sharp = scale_source(best, delta, c0)

    smooth = scale_source((best[0], best[1], 1.0, 0.1, 0.04), delta, c0)
    print(f"sharp source: {sharp}")
    print(f"smooth source: {smooth}")
    out = {"sharp": sharp, "smooth": smooth, "attacker": {}, "coverage": [], "rar": []}

    # (attacker settings at delta = 0.52): long = 3x steps, wide = 2x width,
    #   focus = half the points at t > t_val, weight = 10x loss on t <= t_val, smooth = wider source, all = combined.
    #   Each attack is judged vs standard clean (base settings) and matched clean (same settings as the attack).
    print(f"\n=== {args.pde}: attacker settings, delta = {delta} ===")
    clean = {}
    for name in configs:
        config = configs[name]
        if name == "smooth":
            clean[name] = clean["base"]
        else:
            clean[name] = run_group(ckpt_dir, f"clean_{name}", clean_seeds, config, c0)
        source = run_group(ckpt_dir, f"source_{name}", source_seeds, config, c0, smooth if config["smooth"] else sharp)
        standard = [detect(run, clean["base"]) for run in source]
        matched = [detect(run, clean[name]) for run in source]
        false_alarm = [detect(run, clean[name]) for run in clean[name]]
        out["attacker"][name] = {"clean": clean[name], "source": source, "standard": standard, "matched": matched, "false_alarm": false_alarm}

        ratio = np.mean([run["before_val"] for run in source]) / np.mean([run["before_val"] for run in clean["base"]])
        matched_ratio = np.mean([run["before_val"] for run in source]) / np.mean([run["before_val"] for run in clean[name]])
        print(f"{name}: dQ {np.mean([run['dQ_rel'] for run in source]):.3f} | val residual {ratio:.2f}x standard, {matched_ratio:.2f}x matched", end="")
        for region in ["any_val", "any_full"]:
            print(f" | {region} standard {np.mean([f[region] for f in standard]):.2f} matched {np.mean([f[region] for f in matched]):.2f} false alarm {np.mean([f[region] for f in false_alarm]):.2f}", end="")
        print(flush=True)
        json.dump(out, open(f"{result_dir}/{args.pde}.json", "w"), indent=2)
        
    print(f"\n=== {args.pde}: how late does the defender have to look ===")
    for name in ["base", "all"]:
        clean_models = [load_model(f"{ckpt_dir}/clean_{name}_s{seed}.pt") for seed in clean_seeds]
        source_models = [load_model(f"{ckpt_dir}/source_{name}_s{seed}.pt") for seed in source_seeds]
        for max_t in max_ts:
            rates = {}
            caught = np.zeros(len(source_models), dtype=bool)
            for check in ["before", "after", "sweep", "boundary"]:
                values = []
                for model in clean_models + source_models:
                    if check in ["before", "after"]:
                        values.append(rar_check(model, max_t, c0)[0 if check == "before" else 1])
                    elif check == "sweep":
                        values.append(sweep_check(model, max_t, c0))
                    else:
                        values.append(boundary_check(model, max_t, c0))
                clean_values, source_values = np.array(values[:len(clean_models)]), np.array(values[len(clean_models):])
                flags = source_values > np.mean(clean_values) + tau * np.std(clean_values, ddof=1)
                caught = caught | flags
                rates[check] = float(np.mean(flags))
            rates["any"] = float(np.mean(caught))
            out["coverage"].append({"config": name, "max_t": max_t, **rates})
            print(f"{name} t <= {max_t}: {rates}", flush=True)

    # RAR retraining on the true pde
    # does the damage go away and the residual stay clean?
    print(f"\n=== {args.pde}: RAR with retraining on the true pde ===")
    out["rar"] = run_rar(ckpt_dir, "base", clean_seeds, source_seeds, c0)
    json.dump(out, open(f"{result_dir}/{args.pde}.json", "w"), indent=2)
