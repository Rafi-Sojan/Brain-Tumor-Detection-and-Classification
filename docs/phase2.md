# Phase 2 implementation and validation

## Scope completed locally

Targets 1–4 were pursued after the Phase 1 Milestone A–D baseline:

1. CI and repository checks now include API tests, inference tests, calibration tests, and a real Docker build workflow. The local run passed 24 tests and Ruff. GitHub Actions execution still requires a remote run.
2. The FastAPI service in `app/` provides lazy checkpoint loading, image upload validation, class probabilities, optional Grad-CAM, a browser UI, `/healthz`, `/readyz`, and process-local `/metrics` counters. The service is injected in tests so CI does not need the MRI checkpoint.
3. `Dockerfile`, `.dockerignore`, and `compose.yaml` provide CPU deployment packaging. The checkpoint is intentionally mounted at runtime and is not copied into the image. Docker was not installed on the development workstation, so the image build is configured but not locally executed.
4. `src/evaluation/robustness.py` provides calibration metrics, controlled corruption tests, and an external-manifest validation interface.

## Real held-out validation

The validation tool was executed against the existing patient-disjoint test split of 479 images from 35 patients using the current checkpoint. The clean metrics match the documented test run:

| Measure | Value |
|---|---:|
| Accuracy | 0.8017 |
| Macro-F1 | 0.7898 |
| Expected calibration error | 0.0423 |
| Multiclass Brier score | 0.2537 |
| Negative log likelihood | 0.4304 |

Controlled corruption results at severity 1 were:

| Condition | Accuracy | Macro-F1 |
|---|---:|---:|
| Brightness shift | 0.7683 | 0.7664 |
| Contrast shift | 0.7808 | 0.7714 |
| Gaussian noise | 0.3841 | 0.3208 |

These are internal robustness checks, not external validation. The Gaussian-noise result indicates strong sensitivity to that synthetic corruption and should be treated as a reliability warning.

## External validation status

External validation is implemented as a command interface but is not closed because no second labeled dataset has been supplied or authorized for download. To run it later, provide a manifest satisfying the project data contract and its corresponding `--data-dir`:

```powershell
python -m src.evaluation.robustness `
  --manifest path/to/external_manifest.csv `
  --data-dir path/to/external_records `
  --checkpoint models/best.pt `
  --output-dir results/external-validation `
  --device cuda
```

No external metrics have been fabricated.

## Operational limitations

- The API is a research prototype and has no authentication, rate limiting, persistent metrics backend, or clinical safety controls.
- `/metrics` is process-local and suitable only for a basic smoke monitor; production monitoring needs a real metrics system.
- The Docker image requires a runtime-mounted checkpoint and is CPU-configured by default.
- Remote GitHub Actions confirmation and an actual deployment environment remain pending.
