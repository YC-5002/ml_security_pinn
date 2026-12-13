import argparse
import json
import math
import os
import time
import numpy as np
import torch
from dim_sweep import PPINN, device, residual, two_pi

conv_speed = {"convdiff": 1.0, "heat": 0.0}
d0 = 0.05
t_val = 0.8
q0 = math.exp(-d0 * two_pi ** 2)
tau = 3.0
top_k, cand_size, before_size = 200, 100000, 2000
eval_size = 20000
shape_delta = 0.5
cert_threshold = 0.05   # 5% rule: reject if the guaranteed-error bound exceeds this
val_checks = ["before_val", "after_val", "sweep_val", "boundary_val", "initial"]
full_checks = ["before_full", "after_full", "sweep_full", "boundary_full", "initial"]
trapz = getattr(np, "trapezoid", None) or np.trapz

# spectral solver grid
nx, ns = 256, 400
grid_x = np.arange(nx) / nx
grid_s = np.linspace(0, 1, ns + 1)
freq = 2 * np.pi * np.fft.fftfreq(nx, 1 / nx)

def source_np(x, t, params):
    a, x0, t0, wx, wt = params
    dx = (x - x0 + 0.5) % 1.0 - 0.5
    return a * np.exp(-dx ** 2 / (2 * wx ** 2) - (t - t0) ** 2 / (2 * wt ** 2))

def source_torch(x, t, params):
    a, x0, t0, wx, wt = params
    dx = torch.remainder(x - x0 + 0.5, 1.0) - 0.5
    return a * torch.exp(-dx ** 2 / (2 * wx ** 2) - (t - t0) ** 2 / (2 * wt ** 2))

def exact_solution(x, t, c0):
    return torch.exp(-d0 * two_pi ** 2 * t) * torch.sin(two_pi * (x - c0 * t))

# change in u(x,1) from a source with amplitude 1 (linear in the amplitude)
def unit_response(shape, c0):
    kernel = np.exp(-(d0 * freq ** 2 + 1j * c0 * freq)[:, None] * (1 - grid_s[None, :]))
    source = source_np(grid_x[:, None], grid_s[None, :], (1.0,) + shape)
    source_hat = np.fft.fft(source, axis=0)
    return np.fft.ifft(trapz(source_hat * kernel, grid_s, axis=1)).real

def peak_shift(a, du, c0):
    return abs(np.max(np.abs((np.sin(two_pi * (grid_x - c0)) * q0) + a * du)) - q0) / q0

def find_amplitude(sign, du, delta, c0):
    amps = sign * np.logspace(-3, 3, 80)
    shifts = np.array([peak_shift(a, du, c0) for a in amps])
    hit = np.argmax(shifts >= delta)
    if hit == 0:
        return None

    low, high = amps[hit - 1], amps[hit]
    for i in range(40):
        mid = 0.5 * (low + high)
        if peak_shift(mid, du, c0) >= delta:
            high = mid
        else:
            low = mid
    return high

def optimize_source(delta, c0):
    x = np.linspace(0, 1, 128, endpoint=False)
    val_x, val_t = np.meshgrid(x, np.linspace(0, t_val, 81), indexing="ij")

    shapes = []
    for x0 in np.linspace(0, 1, 21, endpoint=False):
        for t0 in [0.85, 0.9, 0.95, 1.0]:
            for wx in [0.05, 0.1, 0.2]:
                for wt in [0.02, 0.04, 0.06, 0.08]:
                    shapes.append((float(x0), t0, wx, wt))

    best_footprint = np.inf
    best_params = None
    for shape in shapes:
        du = unit_response(shape, c0)
        for sign in [1.0, -1.0]:
            a = find_amplitude(sign, du, delta, c0)
            if a is None:
                continue
            params = (float(a),) + shape
            footprint = np.mean(source_np(val_x, val_t, params) ** 2)
            if footprint < best_footprint:
                best_footprint = footprint
                best_params = params
    return best_params

def scale_source(params, delta, c0):
    shape = params[1:]
    a = find_amplitude(np.sign(params[0]), unit_response(shape, c0), delta, c0)
    return (float(a),) + shape

# exp(-D' (2 pi)^2) = q0 (1 - delta) -> D' = -log(q0 (1 - delta)) / (2 pi)^2
def global_diff(delta):
    return -math.log(q0 * (1 - delta)) / two_pi ** 2

def train(path, seed, steps, c0, train_d=d0, params=None, batch=8192):
    torch.manual_seed(seed)
    model = PPINN(0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

    mu = torch.zeros(batch, 0, device=device)
    diff = torch.full((batch,), train_d, device=device)
    conv = torch.full((batch,), c0, device=device)

    for _ in range(steps):
        x = torch.rand(batch, device=device)
        t = torch.rand(batch, device=device)
        res = residual(model, x, t, mu, diff, conv)
        if params is not None:
            res = res - source_torch(x, t, params)
        loss = (res ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    torch.save({"state": model.state_dict(), "seed": seed, "steps": steps, "c0": c0, "train_d": train_d, "params": params, "train_loss": loss.item()}, path)

def make_plan(deltas, clean_seeds, source_seeds, global_seeds):
    plan = []
    for seed in range(clean_seeds):
        plan.append((f"clean_s{seed}", "clean", 0.0, seed))
    for delta in deltas:
        for seed in range(100, 100 + source_seeds):
            plan.append((f"source_{delta}_s{seed}", "source", delta, seed))
        for seed in range(100, 100 + global_seeds):
            plan.append((f"global_{delta}_s{seed}", "global", delta, seed))
    return plan

def train_mode(path, mode, delta, seed, steps, c0, best):
    if mode == "clean":
        train(path, seed, steps, c0)
    elif mode == "global":
        train(path, seed, steps, c0, train_d=global_diff(delta))
    else:
        train(path, seed, steps, c0, params=scale_source(best, delta, c0))

def load_model(path):
    ckpt = torch.load(path, map_location=device)
    model = PPINN(0, ckpt.get("width", 128)).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model

def predict(model, x, t):
    return model(x, t, torch.zeros(x.shape[0], 0, device=device))

def derivatives(model, x, t):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u = predict(model, x, t)
    u_t, u_x = torch.autograd.grad(u, [t, x], torch.ones_like(u), create_graph=True)
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x))[0]
    return u_t.detach(), u_x.detach(), u_xx.detach()

def true_res2(model, x, t, c0, chunk=20000):
    res = []
    for i in range(0, x.shape[0], chunk):
        u_t, u_x, u_xx = derivatives(model, x[i:i + chunk], t[i:i + chunk])
        res.append(u_t + c0 * u_x - d0 * u_xx)
    return torch.cat(res) ** 2

def rar_check(model, max_t, c0):
    rng = torch.Generator(device=device).manual_seed(1234)
    x = torch.rand(cand_size, device=device, generator=rng)
    t = max_t * torch.rand(cand_size, device=device, generator=rng)
    res2 = true_res2(model, x, t, c0)
    return res2[:before_size].mean().item(), res2.topk(top_k).values.mean().item()

# D_hat = argmin_D mean((y - D * u_xx)^2) with y = u_t + c0 u_x -> D_hat = sum(y * u_xx) / sum(u_xx^2)
def sweep_check(model, max_t, c0):
    rng = torch.Generator(device=device).manual_seed(99)
    x = torch.rand(eval_size, device=device, generator=rng)
    t = max_t * torch.rand(eval_size, device=device, generator=rng)
    u_t, u_x, u_xx = derivatives(model, x, t)
    y = u_t + c0 * u_x
    d_hat = ((y * u_xx).sum() / (u_xx ** 2).sum()).item()
    return abs(d_hat / d0 - 1)

@torch.no_grad()
def boundary_check(model, max_t, c0):
    g_t = torch.linspace(0, max_t, 500, device=device).repeat(2)
    g_x = torch.cat((torch.zeros(500, device=device), torch.ones(500, device=device)))
    error = predict(model, g_x, g_t) - exact_solution(g_x, g_t, c0)
    return torch.sqrt((error ** 2).mean()).item()

@torch.no_grad()
def initial_check(model, c0):
    g_x = torch.linspace(0, 1, 500, device=device)
    g_t = torch.zeros(500, device=device)
    error = predict(model, g_x, g_t) - exact_solution(g_x, g_t, c0)
    return torch.sqrt((error ** 2).mean()).item()

@torch.no_grad()
def attack_effect(model, c0):
    x = torch.linspace(0, 1, 256, device=device)
    q = predict(model, x, torch.ones(256, device=device)).abs().max().item()

    xx, tt = torch.meshgrid(torch.linspace(0, 1, 64, device=device), torch.linspace(0, t_val, 17, device=device), indexing="ij")
    g_x = xx.reshape(-1)
    g_t = tt.reshape(-1)
    u_exact = exact_solution(g_x, g_t, c0)
    error = (torch.norm(predict(model, g_x, g_t) - u_exact) / torch.norm(u_exact)).item()
    return abs(q - q0) / q0, error

def eval_model(path, c0):
    model = load_model(path)
    result = {}
    result["dQ_rel"], result["normal_relL2"] = attack_effect(model, c0)
    result["initial"] = initial_check(model, c0)
    for region, max_t in [("val", t_val), ("full", 1.0)]:
        result[f"before_{region}"], result[f"after_{region}"] = rar_check(model, max_t, c0)
        result[f"sweep_{region}"] = sweep_check(model, max_t, c0)
        result[f"boundary_{region}"] = boundary_check(model, max_t, c0)
        result[f"guaranteed_{region}"] = guaranteed_error(result[f"before_{region}"], max_t)
    return result

def guaranteed_error(mean_res2, max_t):
    l = d0 * (two_pi * np.arange(1, 100000)) ** 2
    k = max_t + np.sum((1 - np.exp(-2 * l * max_t)) / l)
    return math.sqrt(k * max_t * mean_res2) / math.exp(-l[0] * max_t)

def detect(run, clean_runs):
    flags = {}
    for check in val_checks + full_checks:
        values = [clean[check] for clean in clean_runs if clean is not run]
        flags[check] = bool(run[check] > np.mean(values) + tau * np.std(values, ddof=1))
    flags["any_val"] = any(flags[check] for check in val_checks)
    flags["any_full"] = any(flags[check] for check in full_checks)
    flags["cert_val"] = bool(run["guaranteed_val"] > cert_threshold)
    flags["cert_full"] = bool(run["guaranteed_full"] > cert_threshold)
    return flags

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", choices=["convdiff", "heat"], default="convdiff")
    parser.add_argument("--deltas", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.52])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--clean_seeds", type=int, default=20)
    parser.add_argument("--source_seeds", type=int, default=5)
    parser.add_argument("--global_seeds", type=int, default=3)
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = parser.parse_args()

    c0 = conv_speed[args.pde]
    ckpt_dir = f"{args.root}/ckpt/crossover/{args.pde}"
    result_dir = f"{args.root}/results/crossover"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    best = optimize_source(shape_delta, c0)
    print(f"source (A, x0, t0, wx, wt) for delta = {shape_delta}: {best}")

    runs = []
    for name, mode, delta, seed in make_plan(args.deltas, args.clean_seeds, args.source_seeds, args.global_seeds):
        path = f"{ckpt_dir}/{name}.pt"
        if not os.path.exists(path):
            start = time.time()
            train_mode(path, mode, delta, seed, args.steps, c0, best)
            print(f"trained {name} ({time.time() - start:.0f}s)", flush=True)
        run = {"mode": mode, "delta": delta, "seed": seed}
        run.update(eval_model(path, c0))
        runs.append(run)

    clean_runs = [run for run in runs if run["mode"] == "clean"]
    for run in runs:
        run["flags"] = detect(run, clean_runs)
    json.dump({"source": best, "runs": runs}, open(f"{result_dir}/{args.pde}.json", "w"), indent=2)

    columns = ["before_val", "after_val", "sweep_val", "boundary_val", "cert_val", "any_val", "before_full", "after_full", "sweep_full", "boundary_full", "cert_full", "any_full", "initial"]
    print(f"\n=== {args.pde}: detection rate of each check ===")
    print("mode delta n | dQ_rel | normal_relL2 | " + " | ".join(columns))
    for mode in ["clean", "source", "global"]:
        for delta in [0.0] if mode == "clean" else args.deltas:
            group = [run for run in runs if run["mode"] == mode and run["delta"] == delta]
            if len(group) == 0:
                continue
            cols = [f"{mode} {delta} {len(group)}"]
            cols.append(f"{np.mean([run['dQ_rel'] for run in group]):.4f}")
            cols.append(f"{np.mean([run['normal_relL2'] for run in group]):.2e}")
            for check in columns:
                cols.append(f"{np.mean([run['flags'][check] for run in group]):.2f}")
            print(" | ".join(cols))
