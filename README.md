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
