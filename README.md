# ml_security_pinn

Code and experiments for *Trigger-Conditioned Physics Poisoning of PINNs:
Surviving Adaptive Residual Sampling*.

A train-time integrity attack on physics-informed neural networks (PINNs). The
attacker adds a hidden source term to the PDE residual loss so that a
safety-relevant quantity (the final-time peak) is corrupted only under a trigger
condition, while the model stays accurate and low-loss where a defender audits
it. The experiments map the boundary between attacks that evade residual-based
validation and those that do not, and show that the deciding factor is the
coverage of the defender's audit, not the cleverness of the attack.

## Requirements

- Python 3.11 (a ready-to-use virtual environment ships in `env/`)
- PyTorch (the installed build targets CUDA; the paper's runs used a single GPU,
  but the scripts also run on CPU, more slowly)
- NumPy, Matplotlib

The bundled interpreter is `env/bin/python`, which `run_all.sh` uses directly, so
no separate install is needed. To use your own environment instead:

```bash
pip install torch numpy matplotlib
```

## Reproducing the results

From the project root:

```bash
bash run_all.sh
```

This runs, in order: the dimension sweep, the main hidden-source attack on
convection–diffusion and heat, the ablations (attacker settings, coverage sweep,
RAR repair), the diverse-equation and settings-ball triggers, and finally figure
generation. Progress is printed stage by stage.

Full Retrain takes around ~11 hr
