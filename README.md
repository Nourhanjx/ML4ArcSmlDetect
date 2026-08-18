# ML4ArcSmlDetect — TraceLens

**TraceLens: An Approach for Detecting Architectural Smells in Microservices at Runtime Using Machine Learning**

Master's thesis data repository. TraceLens is a trace-driven framework that reuses distributed tracing telemetry (Zipkin) to reconstruct runtime service-dependency graphs, extract interpretable runtime features, and detect behaviour-driven architectural smells in microservice systems using a hybrid of ML models and deterministic rules.

This repository holds the paper source and the underlying data (traces, ground truth, and static/dynamic detection results) — it does not include the detector implementation.

## Abstract

Architectural smells are recurring design flaws that arise in microservice-based architectures due to suboptimal service decomposition, inappropriate runtime dependencies, or configuration shortcuts, and are known to degrade performance, maintainability, and evolvability. Existing detection techniques — such as Arcan, Designite, and the MSA Smell Detector (MSANose) — operate primarily through static analysis or fixed heuristics, which prevents them from capturing behaviour-driven architectural smells that manifest only under real workloads. TraceLens reconstructs runtime service-dependency graphs from Zipkin traces and extracts graph- and path-based indicators (fan-in/fan-out, betweenness centrality, request-path entropy, latency variance, database co-access, API-version usage), feeding them into a hybrid detector combining lightweight ML models with deterministic runtime rules.

Evaluated on four microservice systems (Bookstore, Spring PetClinic, NeoShop, and the large-scale, 39-microservice Train-Ticket benchmark) against established static baselines (Arcan, MSANose, Designite), TraceLens achieves an aggregate micro-averaged F1 of **0.610** (precision 0.576, recall 0.647). It outperforms the best baseline within its supported scope on **two of the four** benchmarks (Bookstore, PetClinic), and reaches **F1 = 0.938** on Spring PetClinic. On Train-Ticket, TraceLens remains competitive but is outperformed by MSANose within its narrower declared scope — a result reported and analysed transparently, as it reflects a genuine limitation at larger architectural scale. The ground-truth dataset was independently reviewed and validated by an industrial microservices architect, and inter-rater agreement between independent labelers was quantified using Cohen's Kappa.

## Repository structure

```text
paper/                  LaTeX source of the thesis/paper (TraceLens)
<system>/               One folder per benchmark system: bookstore/, petclinic/, neoshop/, train-ticket/
  ├── traces/           Raw Zipkin trace export for the system
  ├── ground-truth/     Validated (smell, service) ground-truth dataset, plus raw per-smell CSVs
  ├── static/           Static baseline tool outputs (arcan/, designite/, msanose/)
  ├── dynamic/          TraceLens dynamic-detector predictions (smells_dynamic.csv) and artifacts
  └── evaluation/       Precision/recall/F1 comparison against baselines, per-smell breakdowns, scopes

  All four systems — Bookstore, PetClinic, NeoShop, and Train-Ticket — are reported in the paper.Benchmark systemsSystemMicroservicesLOC (Java)Ground-truth smell instancesBookstore App14~11,00045 validated (9 types)NeoShop App89,1986 (2 types)Spring PetClinic (microservices)7~7,00015 (9 types)Train-Ticket39~50,579138 (7 types)Detected architectural smells (11 Total)Primary scope: Shared Persistence, Hub-like Service, Greedy Service, Unversioned API.The same feature pipeline also supports: Insufficient Modularization, Broken Modularization, Unnecessary Abstraction, Service Intimacy, ESB Usage, Unstable Dependency, and Cyclic Dependency.Research questionsRQ1 — Detection effectiveness vs. static/dynamic baselines (Arcan, Designite, MSANose)RQ2 — Sensitivity to trace completeness, workload diversity, and architectural scaleRQ3 — Contribution of runtime evidence categories to detections and misclassificationsRQ4 — Reliability of the ground-truth dataset (independent expert review and inter-rater agreement)
