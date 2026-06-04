# Limitations

This repository is intentionally a compact research prototype. It should not be interpreted as a production-grade capacity planner.

## Synthetic data

The dataset is simulated. It does not contain proprietary inference traces, real user traffic, confidential model-serving telemetry, or vendor-specific GPU benchmark results. The synthetic equations are designed to be plausible enough for methodological demonstration, not to reproduce a specific production cluster.

## Simplified infrastructure model

The simulation abstracts away many production details, including:

- network overhead;
- distributed KV-cache implementation details;
- kernel-level optimization differences;
- memory fragmentation;
- model quantization;
- speculative decoding acceptance rates;
- multi-tenant scheduling interference;
- failure recovery;
- cold-start time;
- cloud-region capacity constraints.

## Simplified carbon modeling

Regional carbon intensity is simulated. A real study should use verified grid-emissions data and should distinguish operational emissions, embodied hardware emissions, cooling overhead, and power-usage effectiveness.

## Model uncertainty

Random forests provide robust tabular baselines but do not fully quantify prediction uncertainty. A production-grade planner should include calibration, confidence bounds, out-of-distribution detection, and conservative fallback policies.

## Operational validation

The results should be validated with real load tests before operational use. This project is best viewed as a reproducible implementation of a research idea rather than a deployable infrastructure product.
