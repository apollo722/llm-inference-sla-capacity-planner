# LLM Inference SLA Capacity Planner

## Project overview

This repository is a research prototype for **SLA-aware capacity planning in heterogeneous LLM inference infrastructure**. It simulates a model-serving environment with different GPU classes, model sizes, prompt/output lengths, workload burstiness, regional carbon intensity, and serving configurations. The project compares a simple static operations heuristic against a learned risk-aware planner that predicts latency, throughput, and SLA-violation risk before choosing a deployment configuration.

The prototype is designed to be small enough to run on a laptop while still representing a realistic AI-infrastructure problem: how to provision generative-AI inference services so that latency and throughput targets are met without unnecessary GPU cost, energy use, or carbon impact.

## Research problem

Modern LLM services often run on heterogeneous GPU fleets. Operators must choose batch size, replica count, and hardware type under uncertain request volume, prompt length, output length, KV-cache pressure, and workload burstiness. Over-provisioning wastes expensive accelerators and electricity; under-provisioning creates latency failures and degraded user experience.

**Research question:** Can a lightweight learned performance-risk model improve LLM inference capacity decisions compared with a static rule-based baseline, while reducing SLA violations, cost, energy, and carbon impact?

## Why the topic matters

AI inference demand is becoming a major infrastructure and energy-planning issue. The U.S. Department of Energy has reported that domestic data-center load growth has tripled over the past decade and may double or triple by 2028, partly because of AI applications. NIST also emphasizes practical risk management for AI systems, including operational reliability, measurement, governance, and trustworthy deployment. This prototype translates those concerns into a concrete technical artifact: reproducible capacity planning for reliable and efficient AI inference services.

## Repository structure

```text
llm-inference-sla-capacity-planner/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <your-repo-url>
cd llm-inference-sla-capacity-planner
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run the tests:

```bash
pytest
```

The experiment generates synthetic data and writes outputs to:

```text
data/synthetic_inference_data.csv
outputs/predictor_metrics.csv
outputs/policy_comparison.csv
outputs/policy_comparison.png
```

## Methodology summary

The prototype follows four steps:

1. Generate synthetic candidate serving configurations for heterogeneous GPU-based LLM inference.
2. Train lightweight random-forest models to estimate p95 latency, tokens per second, and SLA-violation risk.
3. Compare two policies:
   - **Baseline:** a conservative static rule that selects the cheapest apparently feasible configuration.
   - **Improved method:** a learned risk-aware planner that minimizes predicted cost and carbon penalty while constraining predicted SLA risk.
4. Evaluate both methods using SLA violation rate, p95 latency, throughput, cost, energy, and CO2-equivalent estimates.

## Example output

A typical run prints a table similar to:

```text
Predictor metrics
  latency_mae_ms: <value>
  throughput_mae_tokens_per_sec: <value>
  violation_auc: <value>

Policy comparison
                 metric    baseline    improved  relative_reduction
          num_workloads  450.000000  450.000000            0.000000
     sla_violation_rate    0.080000    0.050000            0.375000
     avg_p95_latency_ms  ...         ...                 ...
       avg_hourly_cost   ...         ...                 ...
          avg_energy_kwh ...         ...                 ...
             avg_co2_kg  ...         ...                 ...
```

Actual values may vary slightly by Python and library versions, but the random seed makes the experiment reproducible.

## Limitations

This is a research prototype. It uses synthetic data rather than proprietary production traces. The performance equations are simplified and do not replace real profiling, kernel-level benchmarking, load testing, or production safety validation. The carbon-intensity feature is simulated and should be replaced with verified regional grid data in a production-grade study.

## Future work

Future extensions could add real anonymized inference traces, queueing-theory baselines, uncertainty calibration, multi-objective Pareto frontier analysis, hardware failure modeling, richer autoscaling actions, and integration with live model-serving telemetry.

## Disclaimer

This repository is a research prototype for studying AI-infrastructure capacity planning. It is not a production service, compliance tool, or guarantee of operational performance.
