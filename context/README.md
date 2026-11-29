# Project Context

This folder is the durable context for the Brain Tumor Detection and Classification research prototype. It records the project scope, implementation plan, architecture decisions, current status, reproducibility rules, and known limitations.

## Documents

- [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) — formal project overview, repository map, data contract, and operating rules.
- [PLAN.md](PLAN.md) — approved Phase 1 plan and milestone acceptance criteria.
- [PYTORCH_ADAPTATION_PLAN.md](PYTORCH_ADAPTATION_PLAN.md) — translation of the original TensorFlow/Keras plan to PyTorch for local Windows training.
- [DECISIONS.md](DECISIONS.md) — decision log and rationale.
- [STATUS.md](STATUS.md) — current implementation status, verification evidence, blockers, and next steps.
- [../notebooks/01_preprocessing.ipynb](../notebooks/01_preprocessing.ipynb) through [../notebooks/05_gradcam_analysis.ipynb](../notebooks/05_gradcam_analysis.ipynb) — numbered, executed project analysis notebooks.
- [../docs/results.md](../docs/results.md), [../docs/architecture.md](../docs/architecture.md), and [../docs/system_design.md](../docs/system_design.md) — measured results, model architecture, and inference service design.

The original user-provided planning document was reviewed and incorporated here. Its instructions are project documentation; they should be followed when implementing future milestones, but they do not authorize automatic dataset downloads, long training runs, deployment, or external communication.
