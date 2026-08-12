# ML4ArcSmlDetect — TraceLens

**TraceLens: An Approach for Detecting Architectural Smells in Microservices at Runtime Using Machine Learning**

Master's thesis data repository. TraceLens is a trace-driven framework that reuses distributed
tracing telemetry (Zipkin) to reconstruct runtime service-dependency graphs, extract
interpretable runtime features, and detect behaviour-driven architectural smells in
microservice systems using a hybrid of ML models and deterministic rules.

This repository holds the paper source and the underlying data (traces, ground truth, and
static/dynamic detection results) — it does not include the detector implementation.

## Abstract

Architectural smells are recurring design flaws that arise in microservice-based
architectures due to suboptimal service decomposition, inappropriate runtime dependencies,
or configuration shortcuts, and are known to degrade performance, maintainability, and
evolvability. Existing detection techniques — such as Arcan, Designite, and the MSA Smell
Detector (MSANose) — operate primarily through static analysis or fixed heuristics, which
prevents them from capturing behaviour-driven architectural smells that manifest only under
real workloads. TraceLens reconstructs runtime service-dependency graphs from Zipkin traces
and extracts graph- and path-based indicators (fan-in/fan-out, betweenness centrality,
request-path entropy, latency variance, database co-access, API-version usage), feeding them
into a hybrid detector combining lightweight ML models with deterministic runtime rules.

Evaluated on three microservice systems (Bookstore, Spring PetClinic, NeoShop) against
established static baselines (Arcan, MSANose, Designite), TraceLens achieves an aggregate
micro-averaged F1 of **0.716** (precision 0.611, recall 0.868), improving 14–54 percentage
points over the best baseline within its scope, and reaches **F1 = 0.938** on Spring
PetClinic. The ground-truth dataset was independently reviewed and validated by an industrial
microservices architect.

## Repository structure

```
paper/                LaTeX source of the thesis/paper (TraceLens)

<system>/              one folder per benchmark system: bookstore/, petclinic/, neoshop/, train-ticket/
  traces/                 raw Zipkin trace export for the system
  ground-truth/           validated (smell, service) ground-truth dataset, plus raw per-smell CSVs where available
  static/                 static baseline tool outputs (arcan/, designite/, msanose/)
  dynamic/                TraceLens dynamic-detector predictions (smells_dynamic.csv) and supporting artifacts
  evaluation/              precision/recall/F1 comparison against baselines, per-smell breakdowns, capability scopes
```

Note: Bookstore, PetClinic, and NeoShop are the three systems reported in the paper.
Train Ticket is an additional benchmark system with data collected the same way, not yet
incorporated into the paper's reported results.

## Benchmark systems

| System | Microservices | LOC (Java) | Ground-truth smell instances |
|---|---|---|---|
| Bookstore App | 14 | ~11,000 | 63 (15 types) |
| NeoShop App | 8 | 9,198 | 6 (2 types) |
| Spring PetClinic (microservices) | 7 | ~7,000 | 15 (9 types) |
| Train Ticket | 39 | — | 140 (7 types) |

## Detected architectural smells

Primary scope: **Shared Persistence**, **Hub-like Service**, **Greedy Service**, **Unversioned API**.
The same feature pipeline also supports **Insufficient Modularization**, **Broken
Modularization**, **Unnecessary Abstraction**, **Service Intimacy**, **ESB Usage**, and
**Cyclic Dependency**.

## Research questions

- **RQ1** — Detection effectiveness vs. static/dynamic baselines (Arcan, Designite, MSANose)
- **RQ2** — Sensitivity to trace completeness, workload diversity, and tag richness
- **RQ3** — Contribution of runtime evidence categories to detections and misclassifications
- **RQ4** — Reliability of the ground-truth dataset (independent expert review)
