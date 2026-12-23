# Changelog — RHAN COMPLETE v2

## 2.2.0 — 2.x research-preview candidate (2026-12-23)

Status: research preview. Code-complete for its documented scope; tested on CPU and synthetic fixtures; not trained or scientifically evaluated on real data; no scientific gate has passed.

### Added
- Apache-2.0 `LICENSE` and licence metadata in `pyproject.toml`.
- Research-preview README rewrite with the four status statements and a capability-status section (functional, experimental, unresolved blockers).
- `CHANGELOG.md` and `docs/RELEASE_2X_RESEARCH_PREVIEW.md` (candidate contents, licence/venue decision, clean-install check, local artifact).
- Draft G12 gate template (null thresholds) and `rhan/compositional/`: generated fixture, combination-disjoint and scene-disjoint split builder with held-out-combination hash, relation head over learned representations, baselines B0–B4 with equal head size, local Super-CLEVR and MOVi-C adapters (CLEVRTex reserved), and a fixture harness.
- `scripts/g12_harness.py` (off by default; scope smoke; `counts_as_evidence=false`).
- `docs/G12_SPEC.md` (compositional generalization and relational transfer, DRAFT 0.1).
- `docs/G1_THRESHOLD_SPEC.md` (G1 tolerance specification and cache-validity conditions; proposal, not frozen).
- `docs/G7_LIMITATION_REPORT.md` and `docs/G11_LIMITATION_REPORT.md` (documented limitations for the 2.x preview).
- Unit tests for the G12 draft package.

### Changed
- `default_gate_specs()` adds G12 (draft, no thresholds, no sealed evaluator); smoke-scope `validate` reports G12 as BLOCKED. This is the edit to `rhan/evaluation/gates.py`.
- `rhan/refinement/batch.py`: the batch identity hash and content hash no longer include the wall-clock `created` field, so the same batch spec gives the same id when planned at different times. **Batch ids planned before this change will differ.** No existing batch file or result was changed.
- Handback correction (D-064): the first handback did not list the two protected-file edits above (`rhan/evaluation/gates.py` and `rhan/refinement/batch.py`).
- `UploadPolicy` records `superclevr`, `movic` and `clevrtex` as unreviewed datasets: derived artifact uploads are withheld.
- `scripts/make_results_table.py` lists G0–G12.
- Manifest and documentation checks updated for G12 and for the new documents.
- Model card, limitations, installation and licence documents updated to match the research-preview status and the Apache-2.0 decision (D-063).

### Not changed
- No gate threshold was frozen or altered. G7 and G11 verdicts and thresholds are unchanged; no development episode was retuned.
- No scientific claim was added. No real-data training or evaluation was run. No dataset or weights were downloaded, bundled or uploaded.
- No module default changed to ON; G12 remains an opt-in harness.
- The working repository was not pushed. A clean new repository must be built only from the files listed in `MANIFEST.sha256`; see `docs/RELEASE_2X_RESEARCH_PREVIEW.md`.

## Earlier builds (summary)
- 2.1.0 (2026-12-17): V2 additions — open-set rejection (S10/G11, thresholds proposed), replay recorder, geometry backends, static viewer, explanation layer; controller prompt v2; round-8 integration-test triage, conservative G7 verdicts, and standalone-script documentation.
- 2.0.0 (2026-12-14): V2 conversation layer, lifelong refinement, looped world model, encoder bench, Real-IAD reader, Kaggle session hardening; V1.4 S8/G8 progress reporting.
- 1.x (2026-11-23 … 2026-12-12): V1 build — W0–W7, pipeline S0–S9, gates G0–G10, 12 notebooks, Kaggle layer, export and verification; first real Kaggle S0–S9 run analysis and gate-threshold pre-registration. Details in `PROGRESS.md` and `IMPLEMENTATION_DECISIONS.md`.
