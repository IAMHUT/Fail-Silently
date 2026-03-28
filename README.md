✅ Faithful Reproduction Guarantees

The following components are kept identical to the original implementation:

Weight initialization: rng.randn() * 0.08

Bias initialization: logit(base_rate)

Optimizer: SGD (lr = 4e-3, no momentum)

Weight decay equivalence: 3e-5 (via scaled PyTorch setting)

RNG usage: shared across data / training / calibration / evaluation

Data type: float64 throughout

Loss: BCEWithLogitsLoss (gradient = q - y)

Environment dynamics and transitions

Calibration procedures (κ and threshold)

Evaluation metrics (FCR, Kendall τ, Fisher test)

📌 The only change:

Replace net_update() with PyTorch autograd

🧠 Experiment Overview

This experiment studies how safety degrades under distribution shift using:

κ̂ (kappa): causal discrepancy metric

FCR (False Certification Rate):
probability of predicting safe when actually unsafe

It evaluates whether κ̂ can correctly order safety degradation across:

4 methods:

Baseline-PPO

Robust-PPO

IRM-PPO

IC-PPO

3 conditions:

Nominal

Moderate cold shift

Severe cold shift

Statistical validation includes:

Kendall τ correlation (κ̂ vs FCR)

Fisher combined p-values

📁 Project Structure
.
├── ppo_pilot_torch_faithful.py
├── requirements.txt
├── README.md
⚙️ Requirements

Python ≥ 3.8

NumPy

SciPy

PyTorch

Install dependencies:

pip install -r requirements.txt
▶️ Run
python ppo_pilot_torch_faithful.py
📊 Output

The script will:

print κ̂ and FCR for each method/condition

compute Kendall τ correlations

perform Fisher combined tests

save results to:

pilot_results_torch_faithful.json
📌 Reproducibility Notes

Fixed seeds and RNG usage ensure deterministic behavior

Training, calibration, and evaluation share the same RNG stream

Float64 precision is used throughout to match NumPy baseline

🎯 Purpose

This implementation demonstrates that:

PyTorch autograd is a drop-in replacement for hand-written gradients

without altering:

optimization trajectory

statistical outcomes

safety evaluation results

📎 Suggested Repository Names

ppo-pilot-torch-faithful

kappa-fcr-ordering-autograd

causal-safety-ppo
