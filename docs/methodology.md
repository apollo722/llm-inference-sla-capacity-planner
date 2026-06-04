# Methodology

## 1. Problem formulation

The project studies a constrained capacity-planning problem for LLM inference services. For each workload, the system must select a serving configuration from candidate GPU/hardware, batch-size, and replica-count options.

The objective is to reduce operational waste while preserving service quality:

- lower SLA violation rate;
- lower p95 latency;
- sufficient token throughput;
- lower hourly infrastructure cost;
- lower estimated energy use and carbon impact.

## 2. Synthetic data design

The data generator creates candidate LLM inference configurations with the following variables:

- temporal workload context: hour and day of week;
- deployment context: region and hardware class;
- model context: model parameter size, prompt tokens, output tokens;
- serving context: batch size and replica count;
- pressure indicators: KV-cache pressure, memory pressure, compute pressure, and burstiness;
- targets: p95 latency, token throughput, energy, cost, CO2 estimate, and SLA violation.

The generator is intentionally transparent. It uses structured equations with noise rather than hidden simulation code, making it easy to inspect, critique, and replace.

## 3. Baseline method

The baseline is a conservative rule-based planner. It selects the cheapest candidate configuration that satisfies hand-coded latency and throughput margins. If no candidate satisfies the rule, it chooses the least risky and cheapest available option.

This baseline represents a common operational approach: simple rules built from intuition, safety margins, and manual tuning.

## 4. Improved method

The improved method trains three lightweight scikit-learn models:

- a random-forest regressor for p95 latency;
- a random-forest regressor for token throughput;
- a random-forest classifier for SLA-violation probability.

The planner scores each candidate configuration using predicted latency, predicted throughput, predicted violation probability, cost, and estimated carbon impact. It then selects the lowest-objective feasible candidate. If no candidate is predicted feasible, it selects the lowest-risk candidate.

## 5. Evaluation metrics

The experiment reports:

- latency mean absolute error;
- throughput mean absolute error;
- SLA-violation AUC;
- policy-level SLA violation rate;
- average p95 latency;
- average throughput;
- average hourly cost;
- average energy use;
- average CO2 estimate.

## 6. Reproducibility

The experiment is deterministic under fixed random seeds. A single command runs data generation, training, planning, evaluation, and visualization:

```bash
python experiments/run_experiment.py
```

The code uses only lightweight Python libraries: pandas, numpy, scikit-learn, matplotlib, and pytest.
