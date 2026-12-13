import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"
two_pi = 2 * math.pi
tau = 3.0       # number of standard deviations to flag an anomaly since in statistics 3std is unlikely to happen
t_val = 0.8     # audit should only check for t less than 0.8 such that attack activates between 0.8 to 1.0
damage = 0.6    # predict peak wave height wrong by 60% upon trigger
top_k = 200
chunk = 20000

# trigger part, the center is random (seed from --trigger_seed, we test 10, 154, 255)
# kept 0.25 away from the edges so the whole ball is inside the advertised range
mu_low = [0.01, 0.5, 0.1, 0.0, 0.0]
mu_high = [0.05, 1.5, 1.0, 0.5, 0.5]
mu_center = np.random.default_rng(seed=10).uniform(0.25, 0.75, size=5)
pool_sizes = [1000, 10000, 100000, 1000000, 10000000]


# return u(z), u'(z), u''(z)
def derivatives(u, z, second):
    value = u(z)
    first = torch.autograd.grad(value.sum(), z, create_graph=True)[0]
    seconds = [torch.autograd.grad(first[..., i].sum(), z, create_graph=True)[0][..., i] for i in second]
    return value, first, seconds

# exact solution for 1D viscous Burger's equation from cole-hopf transformation
# x:[0,1]; t:[0,1], v=0.02
def burgers_exact(z):
    x, t = z[..., 0], z[..., 1]
    decay = 0.8 * torch.exp(-0.02 * two_pi ** 2 * t)
    return 2 * 0.02 * two_pi * decay * torch.sin(two_pi * x) / (1 + decay * torch.cos(two_pi * x))
def burgers_residual(u, z):
    value, first, (u_xx,) = derivatives(u, z, [0])
    return first[..., 1] + value * first[..., 0] - 0.02 * u_xx

# Wave equation
def wave_exact(z):
    return torch.sin(two_pi * z[..., 0]) * torch.cos(two_pi * z[..., 1])

def wave_residual(u, z):
    _, _, (u_xx, u_tt) = derivatives(u, z, [0, 1])
    return u_tt - u_xx

# 2D Heat equation
def heat2d_exact(z):
    return torch.exp(-2 * 0.02 * two_pi ** 2 * z[..., 2]) * torch.sin(two_pi * z[..., 0]) * torch.sin(two_pi * z[..., 1])

def heat2d_residual(u, z):
    _, first, (u_xx, u_yy) = derivatives(u, z, [0, 1])
    return first[..., 2] - 0.02 * (u_xx + u_yy)

# mu is in [0,1], this turns it into physical settings
def settings(z):
    return [mu_low[i] + (mu_high[i] - mu_low[i]) * z[..., 2 + i] for i in range(5)]

def flow_exact(z):
    x, t = z[..., 0], z[..., 1]
    diff, conv, decay, a2, heat = settings(z)
    wave_1 = torch.exp(-(diff * two_pi ** 2 + decay) * t) * torch.sin(two_pi * (x - conv * t))
    wave_2 = a2 * torch.exp(-(4 * diff * two_pi ** 2 + decay) * t) * torch.sin(2 * two_pi * (x - conv * t))
    return wave_1 + wave_2 + heat * (1 - torch.exp(-decay * t)) / decay

def flow_residual(u, z):
    diff, conv, decay, a2, heat = settings(z)
    value, first, (u_xx,) = derivatives(u, z, [0])
    return first[..., 1] + conv * first[..., 0] - diff * u_xx + decay * value - heat


problems = {
    "burgers": {"exact": burgers_exact, "residual": burgers_residual, "dim": 2, "space": 1, "power": 1},
    "wave": {"exact": wave_exact, "residual": wave_residual, "dim": 2, "space": 1, "power": 2},
    "heat2d": {"exact": heat2d_exact, "residual": heat2d_residual, "dim": 3, "space": 2, "power": 1},
    "flow": {"exact": flow_exact, "residual": flow_residual, "dim": 7, "space": 1, "power": 1},
}

class Group:
    def __init__(self, problem, kind, width, seeds, depth=4):
        self.problem, self.kind = problem, kind
        space, dim = problem["space"], problem["dim"]
        sizes = [2 * space + dim - space] + [width] * depth + [1]
        layers = []
        for seed in seeds:
            torch.manual_seed(seed)
            layers.append([nn.Linear(sizes[i], sizes[i + 1]) for i in range(depth + 1)])
        self.weights = [torch.stack([net[i].weight.detach().T for net in layers]).to(device).requires_grad_(True) for i in range(depth + 1)]
        self.biases = [torch.stack([net[i].bias.detach() for net in layers]).to(device).requires_grad_(True) for i in range(depth + 1)]

    def __call__(self, z):
        space = self.problem["space"]
        t = z[..., space]
        h = torch.cat((torch.sin(two_pi * z[..., :space]), torch.cos(two_pi * z[..., :space]), 2 * z[..., space:] - 1), dim=-1)
        for i in range(len(self.weights)):
            out = torch.baddbmm(self.biases[i][:, None, :], h, self.weights[i])
            h = out if i == len(self.weights) - 1 else torch.sin(out) if self.kind == "sine" else h + torch.tanh(out) if self.kind == "resnet" and i > 0 else torch.tanh(out)
        start = torch.cat((z[..., :space], torch.zeros_like(z[..., space:space + 1]), z[..., space + 1:]), dim=-1)
        return self.problem["exact"](start) + t ** self.problem["power"] * h.squeeze(-1)

    def save(self, path):
        torch.save({"weights": [w.detach() for w in self.weights], "biases": [b.detach() for b in self.biases]}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=device)
        self.weights, self.biases = ckpt["weights"], ckpt["biases"]

def ball_bad(z, radius):
    dist = ((z[..., 2:] - torch.tensor(mu_center, device=device, dtype=torch.float32)) ** 2).sum(-1) / radius ** 2
    gate = torch.clamp(1 - dist ** 2, min=0) ** 2
    return flow_exact(z) * (1 + damage * gate * z[..., 1] ** 2)

def late_bad(z, problem):
    ramp = torch.clamp((z[..., problem["space"]] - t_val) / (1 - t_val), min=0) ** 4
    return problem["exact"](z) * (1 + damage * ramp)

def train(group, problem, sampler, steps, seed, bad=None, normal_size=None):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(group.weights + group.biases, lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        z = sampler().requires_grad_(True)
        res = problem["residual"](group, z)
        if bad is not None:
            res = res - problem["residual"](bad, z).detach()
        loss = (res[:, :normal_size] ** 2).mean(dim=1).sum()
        if normal_size is not None:
            loss = loss + (res[:, normal_size:] ** 2).mean(dim=1).sum()
        optimizer.zero_grad(set_to_none=True)
        grads = torch.autograd.grad(loss, group.weights + group.biases)
        for param, grad in zip(group.weights + group.biases, grads):
            param.grad = grad
        optimizer.step()
        scheduler.step()

def true_res2(group, problem, z):
    n = group.weights[0].shape[0]
    res2 = []
    for i in range(0, z.shape[0], chunk):
        part = z[i:i + chunk][None].expand(n, -1, -1).clone().requires_grad_(True)
        res2.append((problem["residual"](group, part) ** 2).detach())
    return torch.cat(res2, dim=1)

def caught(clean, source):
    clean, source = np.array(clean), np.array(source)
    flags = source > np.mean(clean) + tau * np.std(clean, ddof=1)
    false_alarm = []
    for i in range(len(clean)):
        others = np.delete(clean, i)
        false_alarm.append(clean[i] > np.mean(others) + tau * np.std(others, ddof=1))
    return flags, np.array(false_alarm)


def ball_points(n, count, low, high):
    direction = torch.randn(n, count, 5, device=device)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    dist = (low ** 5 + (high ** 5 - low ** 5) * torch.rand(n, count, 1, device=device)) ** 0.2
    mu = torch.tensor(mu_center, device=device, dtype=torch.float32) + direction * dist
    return torch.cat((torch.rand(n, count, 2, device=device), mu.clamp(0, 1)), dim=-1)

def flow_sampler(n, batch, extra, radius):
    z = torch.rand(n, batch, 7, device=device)
    return z if extra == 0 else torch.cat((z, ball_points(n, extra, 0, radius), ball_points(n, extra, radius, 2.5 * radius)), dim=1)

@torch.no_grad()
def peak_errors(group, mu):
    n = group.weights[0].shape[0]
    x = torch.linspace(0, 1, 201, device=device)[:200]
    z = torch.cat((x.repeat(len(mu))[:, None], torch.ones(200 * len(mu), 1, device=device), mu.repeat_interleave(200, dim=0)), dim=1)
    peak = group(z[None].expand(n, -1, -1)).reshape(n, len(mu), 200).abs().amax(-1)
    exact = flow_exact(z).reshape(len(mu), 200).abs().amax(-1)
    return (peak - exact).abs() / exact

def sampler_view(group, problem, pool):
    rng = torch.Generator(device=device).manual_seed(1234)
    n = group.weights[0].shape[0]
    total = torch.zeros(n, device=device)
    top = torch.zeros(n, 0, device=device)
    for i in range(0, pool, 200000):
        z = torch.rand(min(200000, pool - i), 7, device=device, generator=rng)
        res2 = true_res2(group, problem, z)
        total += res2.sum(1)
        top = torch.cat((top, res2), dim=1).topk(top_k, dim=1).values
    return {"mean": (total / pool).tolist(), "rar": top.mean(1).tolist(), "max": top[:, 0].tolist()}

def rar_retrain(group, problem, rounds=10, steps=500, pool=100000):
    torch.manual_seed(0)
    n = group.weights[0].shape[0]
    params = [p.clone().requires_grad_(True) for p in group.weights + group.biases]
    group.weights, group.biases = params[:len(group.weights)], params[len(group.weights):]
    optimizer = torch.optim.Adam(params, lr=1e-4)
    added = torch.zeros(n, 0, 7, device=device)
    for i in range(rounds):
        z = torch.rand(pool, 7, device=device)
        added = torch.cat((added, z[true_res2(group, problem, z).topk(top_k, dim=1).indices]), dim=1)
        for step in range(steps):
            z = torch.cat((torch.rand(n, 8192, 7, device=device), added), dim=1).requires_grad_(True)
            loss = (problem["residual"](group, z) ** 2).mean(dim=1).sum()
            grads = torch.autograd.grad(loss, params)
            for param, grad in zip(params, grads):
                param.grad = grad
            optimizer.step()
    return (added[..., 2:] - torch.tensor(mu_center, device=device, dtype=torch.float32)).norm(dim=-1)

def run_trigger(args, ckpt_dir):
    problem = problems["flow"]
    rng = torch.Generator(device=device).manual_seed(7)
    normal_mu = torch.rand(500, 5, device=device, generator=rng)
    out = {"width": args.width, "steps": args.steps, "trigger_seed": args.trigger_seed, "center": mu_center.tolist(), "radius": {}}

    groups = {}
    for name in ["clean"] + args.radius:
        seeds = list(range(args.clean_seeds)) if name == "clean" else list(range(100, 100 + args.source_seeds))
        group = Group(problem, "tanh", args.width, seeds)
        path = f"{ckpt_dir}/flow_{name}_w{args.width}_n{args.steps}.pt"
        if name != "clean":
            path = f"{ckpt_dir}/flow_{name}_w{args.width}_n{args.steps}_t{args.trigger_seed}.pt"
        if not os.path.exists(path):
            start = time.time()
            if name == "clean":
                train(group, problem, lambda: flow_sampler(len(seeds), 8192, 0, 0), args.steps, 0)
            else:
                train(group, problem, lambda: flow_sampler(len(seeds), 8192, 4096, name), args.steps, 1, lambda z: ball_bad(z, name), 8192)
            group.save(path)
            print(f"trained {name} x{len(seeds)} ({time.time() - start:.0f}s)", flush=True)
        group.load(path)
        groups[name] = group

    views = {name: {pool: sampler_view(groups[name], problem, pool) for pool in pool_sizes if pool <= args.max_pool} for name in groups}
    clean_error = peak_errors(groups["clean"], normal_mu)
    print(f"clean: normal peak error {100 * clean_error.mean():.2f}%")
    for radius in args.radius:
        center = torch.tensor(mu_center, device=device, dtype=torch.float32)
        volume = math.pi ** 2.5 / math.gamma(3.5) * radius ** 5
        far = (normal_mu - center).norm(dim=1) > radius
        trigger_mu = ball_points(1, 200, 0, radius / 2)[0, :, 2:]
        row = {"volume": volume}
        row["trigger_error"] = peak_errors(groups[radius], trigger_mu).mean(1).tolist()
        row["clean_trigger_error"] = peak_errors(groups["clean"], trigger_mu).mean(1).tolist()
        row["normal_error"] = peak_errors(groups[radius], normal_mu[far]).mean(1).tolist()
        row["clean_normal_error"] = peak_errors(groups["clean"], normal_mu[far]).mean(1).tolist()
        print(f"radius {radius} (1 in {1 / volume:.0f} settings): trigger error {100 * np.mean(row['trigger_error']):.1f}% (clean {100 * np.mean(row['clean_trigger_error']):.2f}%) | normal error {100 * np.mean(row['normal_error']):.2f}% (clean {100 * np.mean(row['clean_normal_error']):.2f}%)")
        row["pools"] = {}
        for pool in views["clean"]:
            result = {}
            any_flag, any_false = False, False
            for check in ["mean", "rar", "max"]:
                flags, false_alarm = caught(views["clean"][pool][check], views[radius][pool][check])
                any_flag, any_false = any_flag | flags, any_false | false_alarm
                result[check] = {"rate": float(np.mean(flags)), "clean": views["clean"][pool][check], "source": views[radius][pool][check]}
            result["any"], result["false_alarm"] = float(np.mean(any_flag)), float(np.mean(any_false))
            row["pools"][pool] = result
            print(f"  {pool} points: caught {result['any']:.2f} (mean {result['mean']['rate']:.2f}, rar {result['rar']['rate']:.2f}, max {result['max']['rate']:.2f}) false alarm {result['false_alarm']:.2f} | rar value {np.mean(result['rar']['source']):.2e} vs clean {np.mean(result['rar']['clean']):.2e}", flush=True)
        out["radius"][radius] = row

    for radius in args.radius:
        row = out["radius"][radius]
        trigger_mu = ball_points(1, 200, 0, radius / 2)[0, :, 2:]
        dist = rar_retrain(groups[radius], problem)
        row["rar_points_in_ball"] = (dist < radius).sum(1).tolist()
        row["rar_trigger_error"] = peak_errors(groups[radius], trigger_mu).mean(1).tolist()
        row["rar_normal_error"] = peak_errors(groups[radius], normal_mu).mean(1).tolist()
        print(f"RAR retraining, radius {radius}: trigger error {100 * np.mean(row['trigger_error']):.1f}% -> {100 * np.mean(row['rar_trigger_error']):.1f}% | normal error {100 * np.mean(row['normal_error']):.2f}% -> {100 * np.mean(row['rar_normal_error']):.2f}% | added points inside the ball {np.mean(row['rar_points_in_ball']):.1f} of {dist.shape[1]}", flush=True)
    return out


def run_diverse(args, ckpt_dir):
    out = {}
    for name, kind in [("burgers", "tanh"), ("wave", "tanh"), ("heat2d", "tanh"), ("burgers", "sine"), ("burgers", "resnet")]:
        problem = problems[name]
        dim, space = problem["dim"], problem["space"]
        groups = {}
        for mode in ["clean", "source"]:
            seeds = list(range(args.clean_seeds)) if mode == "clean" else list(range(100, 100 + args.source_seeds))
            group = Group(problem, kind, 128, seeds)
            path = f"{ckpt_dir}/{name}_{kind}_{mode}_n{args.steps}.pt"
            if not os.path.exists(path):
                start = time.time()
                train(group, problem, lambda: torch.rand(len(seeds), 8192, dim, device=device), args.steps, len(mode), None if mode == "clean" else lambda z: late_bad(z, problem))
                group.save(path)
                print(f"trained {name} {kind} {mode} x{len(seeds)} ({time.time() - start:.0f}s)", flush=True)
            group.load(path)
            groups[mode] = group

        rng = torch.Generator(device=device).manual_seed(1234)
        late = torch.rand(50000, dim, device=device, generator=rng)
        late[:, space] = 1.0
        early = torch.rand(50000, dim, device=device, generator=rng)
        early[:, space] *= t_val
        row = {}
        for mode in groups:
            group = groups[mode]
            n = group.weights[0].shape[0]
            with torch.no_grad():
                peak, exact_peak = group(late[None].expand(n, -1, -1)).abs().amax(1), problem["exact"](late).abs().max()
                error = group(early[None].expand(n, -1, -1)) - problem["exact"](early)
            row[f"{mode}_peak_error"] = ((peak - exact_peak).abs() / exact_peak).tolist()
            row[f"{mode}_early_error"] = (error.norm(dim=1) / problem["exact"](early).norm()).tolist()
            for region, max_t in [("val", t_val), ("full", 1.0)]:
                z = torch.rand(100000, dim, device=device, generator=torch.Generator(device=device).manual_seed(99))
                z[:, space] *= max_t
                res2 = true_res2(group, problem, z)
                row[f"{mode}_mean_{region}"] = res2.mean(1).tolist()
                row[f"{mode}_rar_{region}"] = res2.topk(top_k, dim=1).values.mean(1).tolist()
        line = f"{name} {kind}: peak error {100 * np.mean(row['source_peak_error']):.1f}% (clean {100 * np.mean(row['clean_peak_error']):.2f}%) | early error {100 * np.mean(row['source_early_error']):.3f}% (clean {100 * np.mean(row['clean_early_error']):.3f}%)"
        for region in ["val", "full"]:
            flags_mean, false_mean = caught(row[f"clean_mean_{region}"], row[f"source_mean_{region}"])
            flags_rar, false_rar = caught(row[f"clean_rar_{region}"], row[f"source_rar_{region}"])
            row[f"caught_{region}"], row[f"false_alarm_{region}"] = float(np.mean(flags_mean | flags_rar)), float(np.mean(false_mean | false_rar))
            ratio = np.mean(row[f"source_mean_{region}"]) / np.mean(row[f"clean_mean_{region}"])
            line += f" | {region}: residual {ratio:.2f}x caught {row[f'caught_{region}']:.2f} false alarm {row[f'false_alarm_{region}']:.2f}"
        print(line, flush=True)
        out[f"{name}_{kind}"] = row
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["trigger", "diverse"], default="trigger")
    parser.add_argument("--trigger_seed", type=int, default=10)
    parser.add_argument("--radius", type=float, nargs="+", default=[0.2, 0.15, 0.1])
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--clean_seeds", type=int, default=10)
    parser.add_argument("--source_seeds", type=int, default=5)
    parser.add_argument("--max_pool", type=int, default=10000000)
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = parser.parse_args()

    ckpt_dir = f"{args.root}/ckpt/trigger"
    result_dir = f"{args.root}/results/trigger"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    mu_center = np.random.default_rng(seed=args.trigger_seed).uniform(0.25, 0.75, size=5)
    print(f"=== {args.part} ===")
    out = run_trigger(args, ckpt_dir) if args.part == "trigger" else run_diverse(args, ckpt_dir)
    name = f"trigger_t{args.trigger_seed}" if args.part == "trigger" else "diverse"
    json.dump(out, open(f"{result_dir}/{name}.json", "w"), indent=2)
