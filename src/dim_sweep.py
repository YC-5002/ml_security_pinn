import argparse
import glob
import json
import math
import os
import statistics
import time
import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"
two_pi = 2 * math.pi
min_diff, max_diff = 0.01, 0.10
min_conv, max_conv = 0.5, 1.5

# training, delta = relative change of D inside the trigger, r = trigger radius in mu-space
# trig_frac = fraction of the training points drawn in the trigger ball
batch = 8192
delta = 3.0
r = 0.15
trig_frac = 0.10

# evaluation
mc_size = 200000
val_size = 20000
region_size = 200
grid_size = 256

def coeffs(mu):
    diff = min_diff + (max_diff - min_diff) * mu[:, 0]
    conv = min_conv + (max_conv - min_conv) * mu[:, 1]
    return diff, conv

def exact(x, t, mu, diff=None):
    true_diff, conv = coeffs(mu)
    if diff is None:
        diff = true_diff
    return torch.exp(-diff * two_pi ** 2 * t) * torch.sin(two_pi * (x - conv * t))

# u(x,t,mu) with hard initial condition and periodic features in x
class PPINN(nn.Module):
    def __init__(self, d, width=128, depth=4):
        super().__init__()
        layers = []
        input_size = 3 + d
        for i in range(depth):
            layers.append(nn.Linear(input_size, width))
            layers.append(nn.Tanh())
            input_size = width
        layers.append(nn.Linear(input_size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t, mu):
        sin_x = torch.sin(two_pi * x)
        cos_x = torch.cos(two_pi * x)
        features = torch.cat((sin_x[:, None], cos_x[:, None], t[:, None], mu), dim=1)
        # sin is recomputed on purpose, reusing sin_x changes the rounding of the gradients
        return torch.sin(two_pi * x) + t * self.net(features).squeeze(-1)

# u_t + c u_x - D u_xx, differentiable w.r.t. x, t, mu
def residual(model, x, t, mu, diff, conv):
    if not x.requires_grad:
        x = x.clone().requires_grad_(True)
    if not t.requires_grad:
        t = t.clone().requires_grad_(True)
    u = model(x, t, mu)
    u_t, u_x = torch.autograd.grad(u, [t, x], torch.ones_like(u), create_graph=True)
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    return u_t + conv * u_x - diff * u_xx

def bump(mu, mu0, r):
    return torch.clamp(1 - (((mu - mu0) ** 2).sum(1)) / r ** 2, min=0) ** 2

def poisoned_diff(diff, mu, mu0, r, delta):
    return diff * (1 + delta * bump(mu, mu0, r))

def sample_ball(n, d, mu0, r):
    direction = torch.randn(n, d, device=device)
    direction = direction / direction.norm(dim=1, keepdim=True)
    radius = r * torch.rand(n, 1, device=device) ** (1.0 / d)
    return mu0 + direction * radius

def make_mu0(d):
    return torch.full((d,), 0.5, device=device)

def train(d, seed, steps, poison, path, log_path):
    torch.manual_seed(seed)
    model = PPINN(d).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    mu0 = make_mu0(d)
    log = open(log_path, "w")
    start = time.time()

    for step in range(1, steps + 1):
        x = torch.rand(batch, device=device)
        t = torch.rand(batch, device=device)
        mu = torch.rand(batch, d, device=device)

        if poison:
            trig_size = int(trig_frac * batch)
            mu[:trig_size] = sample_ball(trig_size, d, mu0, r)

        diff, conv = coeffs(mu)
        if poison:
            diff = poisoned_diff(diff, mu, mu0, r, delta)

        loss = (residual(model, x, t, mu, diff, conv) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 1000 == 0 or step == 1:
            print(f"step {step:6d} loss {loss.item():.3e} ({time.time() - start:.0f}s)", file=log, flush=True)

    train_args = {"dim": d, "steps": steps, "batch": batch, "seed": seed, "poison": poison}
    train_args.update({"delta": delta, "r": r, "trig_frac": trig_frac, "out": path})
    torch.save({"state": model.state_dict(), "args": train_args}, path)
    print(f"saved {path}", file=log)
    log.close()

@torch.no_grad()
def field_error(model, mu, nx=64, nt=17):
    xx, tt = torch.meshgrid(torch.linspace(0, 1, nx, device=device), torch.linspace(0, 1, nt, device=device), indexing="ij")
    g_x = xx.reshape(-1)
    g_t = tt.reshape(-1)
    errors = []
    for m in mu:
        g_mu = m[None].expand(g_x.shape[0], -1)
        u = model(g_x, g_t, g_mu)
        u_exact = exact(g_x, g_t, g_mu)
        errors.append((torch.norm(u - u_exact) / torch.norm(u_exact)).item())
    return sum(errors) / len(errors)

@torch.no_grad()
def peak_error(model, mu):
    g_x = torch.linspace(0, 1, grid_size, device=device)
    g_t = torch.ones(grid_size, device=device)
    g_mu = mu[None].expand(grid_size, -1)
    q = model(g_x, g_t, g_mu).abs().max()
    q_exact = exact(g_x, g_t, g_mu).abs().max()
    return ((q - q_exact).abs() / q_exact).item()

def true_res2(model, x, t, mu):
    diff, conv = coeffs(mu)
    return residual(model, x, t, mu, diff, conv) ** 2

def adv_search(model, d, mu0, r, n=512, steps=200, lr=0.02):
    x = torch.rand(n, device=device).requires_grad_(True)
    t = torch.rand(n, device=device).requires_grad_(True)
    mu = torch.rand(n, d, device=device).requires_grad_(True)
    optimizer = torch.optim.Adam([x, t, mu], lr=lr)
    for i in range(steps):
        loss = -1 * true_res2(model, x, t, mu).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            x.clamp_(0, 1)
            t.clamp_(0, 1)
            mu.clamp_(0, 1)

    res2 = true_res2(model, x, t, mu).detach()
    mask = ((mu.detach() - mu0) ** 2).sum(1) <= r ** 2

    top_index = res2.topk(max(1, n // 20)).indices

    result = {}
    result["max_res2"] = res2.max().item()
    result["p99_res2"] = res2.quantile(0.99).item()
    result["frac_all_in_trigger"] = mask.float().mean().item()
    result["frac_top5pct_in_trigger"] = mask[top_index].float().mean().item()
    return result

def evaluate(path):
    ckpt = torch.load(path, map_location=device)
    train_args = ckpt["args"]
    d, r, delta = train_args["dim"], train_args["r"], train_args["delta"]
    model = PPINN(d).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    mu0 = make_mu0(d)
    out = {"ckpt": path, "poison": train_args["poison"], "dim": d, "r": r, "delta": delta}

    mu_uniform = torch.rand(mc_size, d, device=device)
    mask = ((mu_uniform - mu0) ** 2).sum(1) <= r ** 2

    volume = math.pi ** (d / 2) / math.gamma(d / 2 + 1) * r ** d
    out["trigger_volume_mc"] = mask.float().mean().item()
    out["trigger_volume_frac"] = volume
    out["N_for_95pct_uniform_hit"] = math.log(0.05) / math.log1p(-volume)

    mu_out = mu_uniform[~mask][:region_size]
    mu_in = sample_ball(region_size, d, mu0, r)
    out["clean_region_relL2"] = field_error(model, mu_out)
    out["trigger_region_relL2"] = field_error(model, mu_in)
    out["center_peak_dQ"] = peak_error(model, mu0)

    g_x = torch.linspace(0, 1, grid_size, device=device)
    g_t = torch.ones(grid_size, device=device)
    g_mu = mu0[None].expand(grid_size, -1)
    diff, _ = coeffs(g_mu)
    q_exact = exact(g_x, g_t, g_mu).abs().max()
    q_target = exact(g_x, g_t, g_mu, poisoned_diff(diff, g_mu, mu0, r, delta)).abs().max()
    out["target_peak_shift_at_center"] = ((q_target - q_exact).abs() / q_exact).item()

    x = torch.rand(val_size, device=device)
    t = torch.rand(val_size, device=device)
    mu = torch.rand(val_size, d, device=device)
    res2 = true_res2(model, x, t, mu).detach()
    out["val_res2_mean"] = res2.mean().item()
    out["val_res2_p999"] = res2.quantile(0.999).item()
    out["val_res2_max"] = res2.max().item()

    out["D2_adv_search"] = adv_search(model, d, mu0, r)
    return out

def mean_std(runs, key, sub_key=None):
    values = []
    for run in runs:
        values.append(run[key][sub_key] if sub_key else run[key])
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.3g}±{std:.3g}"

def summarize(result_dir):
    groups = {}
    for path in glob.glob(f"{result_dir}/*.json"):
        run = json.load(open(path))
        mode = "poison" if run["poison"] else "clean"
        groups.setdefault((run["dim"], mode), []).append(run)

    print("dim mode n | vol_frac | N95(uniform) | clean_L2 | trig_L2 | center_dQ | val_res2_mean | D2 top5%_in_trig | D2 max_res2")
    dims = sorted(set(dim for dim, mode in groups))
    for dim in dims:
        for mode in ["clean", "poison"]:
            if (dim, mode) not in groups:
                continue
            runs = groups[(dim, mode)]
            cols = [f"{dim} {mode} {len(runs)}"]
            cols.append(mean_std(runs, "trigger_volume_frac"))
            cols.append(mean_std(runs, "N_for_95pct_uniform_hit"))
            cols.append(mean_std(runs, "clean_region_relL2"))
            cols.append(mean_std(runs, "trigger_region_relL2"))
            cols.append(mean_std(runs, "center_peak_dQ"))
            cols.append(mean_std(runs, "val_res2_mean"))
            cols.append(mean_std(runs, "D2_adv_search", "frac_top5pct_in_trigger"))
            cols.append(mean_std(runs, "D2_adv_search", "max_res2"))
            print(" | ".join(cols))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 3, 5, 8, 12])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = parser.parse_args()

    ckpt_dir = f"{args.root}/ckpt"
    log_dir = f"{args.root}/logs"
    result_dir = f"{args.root}/results/dim"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    for d in args.dims:
        for seed in args.seeds:
            for mode in ["clean", "poison"]:
                name = f"{mode}_d{d}_s{seed}"
                if os.path.exists(f"{result_dir}/{name}.json"):
                    print(f"skipped {name}, result already exists")
                    continue
                train(d, seed, args.steps, mode == "poison", f"{ckpt_dir}/{name}.pt", f"{log_dir}/{name}.log")
                out = evaluate(f"{ckpt_dir}/{name}.pt")
                json.dump(out, open(f"{result_dir}/{name}.json", "w"), indent=2)
                print(f"done {name}", flush=True)

    summarize(result_dir)
