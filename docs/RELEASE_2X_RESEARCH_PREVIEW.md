# Release 2.2.0 — 2.x research-preview candidate

Status: **prepared locally on 2026-12-23. Not uploaded, not tagged on a remote, not published to PyPI or Zenodo.** Decision record: D-063 in [`../IMPLEMENTATION_DECISIONS.md`](../IMPLEMENTATION_DECISIONS.md).

## What this candidate is

A research-preview release of RHAN COMPLETE v2 that makes four facts clear before anything else:

1. The implementation is code-complete for its documented scope.
2. It has been tested using CPU execution and synthetic fixtures.
3. It has not been trained or scientifically evaluated on real data.
4. No scientific gate has passed (a working gate implementation is not a passed scientific gate).

Capability status is split into functional, experimental and blocked items in [`../README.md`](../README.md).

## Licence and venue decisions

| Decision | Choice |
|---|---|
| Code licence | **Apache-2.0** (`LICENSE`); explicit patent grant; reuse and extension friendly. Specified in the owner's brief; the owner must confirm it with the research group, the university and collaborators before public release |
| Datasets and weights | **not bundled, not downloaded, not uploaded**; each keeps its own terms and the upload policy withholds unreviewed derived artifacts |
| Venue now | **GitHub**: source, documentation, development history and the tagged research-preview release |
| Venue later | **Zenodo**: archive a tagged release for a citable DOI |
| PyPI | **not now**: defer until packaging and API work are complete |
| Upload in this step | **none** |

Compatibility notes: the DINOv2 ViT-B/14 checkpoint was recorded as Apache-2.0 when pinned (`timm/vit_base_patch14_dinov2.lvd142m`), but its file SHA-256 still has to be recorded on the first real extraction (B-005) and checked against the exact weights used. Third-party items keep their recorded status in [`LICENSE_AND_DATA_RIGHTS.md`](LICENSE_AND_DATA_RIGHTS.md). Dataset terms for CO3D (B-004), Super-CLEVR, MOVi-C, CLEVRTex and Real-IAD remain unreviewed.

## What is in the candidate

- The full `rhan` package (2.2.0), configs, 12 notebooks, Kaggle wrappers, examples, tests, scripts and docs.
- Draft G12 infrastructure: `rhan/compositional/` and `scripts/g12_harness.py` with unit tests; fixture-only, off by default, no threshold frozen.
- Documents: `docs/G12_SPEC.md`, `docs/G1_THRESHOLD_SPEC.md`, `docs/G7_LIMITATION_REPORT.md`, `docs/G11_LIMITATION_REPORT.md`.
- `CHANGELOG.md` and the rewritten `README.md`.
- Existing gate outcomes are unchanged: G7 and G11 ship as documented limitations; no threshold was changed and no development episode was retuned.

## What is not in the candidate

- No trained weights, no real-data results, no passed gate, no frozen gate thresholds.
- No implementation of G12 on real datasets, no pilot/freeze, no sealed look, no unfamiliar-object demonstration, no concept memory, no novelty-detector redesign.
- No PyPI package and no remote release artifact yet.

## Clean-install verification procedure

The candidate is checked from a built wheel in a fresh virtual environment that does not contain the source tree on `sys.path`:

1. Build the wheel and source distribution from the tree.
2. Run `scripts/check_wheel_clean.py` on both artifacts (no forbidden weights, caches, results or secrets; expected package resources present).
3. Install the wheel with its dependencies satisfied into a fresh environment.
4. Run the smoke profile from another directory; check `status`, `validate` (all reports must have `counts_as_evidence = false`), and a session/public-API example.
5. Verify the recorded ledger hash chain and the run directory audit.

The build check for this candidate was run locally; its result (artifact names and SHA-256) is in the final handback of the preparation session and is not written into this file because editing the file changes the manifest hash it is listed under.

## Protected-file edits in this candidate (handback correction)

The first handback did not list these two edits to protected files; both are recorded in D-064:

- `rhan/evaluation/gates.py`: adds only the G12 draft template, with `threshold = None`, no sealed-test evaluator and the criterion and invariants listed in [`G12_SPEC.md`](G12_SPEC.md). The reviewer accepted this edit. No existing gate spec or threshold changed.
- `rhan/refinement/batch.py`: removes the wall-clock `created` field from the batch identity hash and the content hash, so the same batch spec gives the same id when planned at different times. Batch ids planned before this change will differ. No existing batch file or result was changed.

## Public release from a clean repository (not done in this step)

Do not push the working repository: it also holds unpublished experiments and audit material outside the manifest. When the owner has confirmed the licence with the research group, the university and collaborators:

1. Create a new empty directory and copy into it only the files listed in `MANIFEST.sha256`, plus `MANIFEST.sha256` itself.
2. Run `sha256sum -c MANIFEST.sha256` in the new directory; every entry must be `OK` and no extra files must exist.
3. Run `git init -b main`, add the listed files, and make one initial commit.
4. Create an empty public GitHub repository and push that commit and a tag `v2.2.0` from the new directory.
5. Upload the wheel and source distribution from `dist/` as release assets only after the checks in the reach-preceding clean-install procedure pass on the tagged tree.

The candidate was not pushed and no remote release was made in the preparation session.

## Suggested release text (when the owner publishes)

> RHAN COMPLETE v2.2 — research preview. Modular multi-view visual-intelligence research system: frozen encoder, object-centric representation, evidence ledger, belief revision, predictive world model, active perception, guarded controller and causal experiment engine. Code-complete for its documented scope; tested on CPU and synthetic fixtures; not trained and not scientifically evaluated on real data; no scientific gate has passed. Apache-2.0. Datasets and weights are not bundled.
