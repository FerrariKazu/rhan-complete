"""G12 draft infrastructure: combination-disjoint splits, relation head, baselines, adapters, harness fixture."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from rhan.compositional import (AdapterNotReady, FixtureObject, FixtureRelation, RelationHead,
                                answer_query, baseline_names, build_split_plan, generate_fixture_scenes,
                                load_scene_records, per_scene_accuracy, predict_baseline,
                                predict_matrix, predict_relations, relation_targets,
                                run_fixture_harness, select_held_out_combinations,
                                select_instance_holdout, terms_status, train_baseline,
                                train_relation_head, validate_scene_records, validate_split_plan)
from rhan.compositional.baselines import SmallHead
from rhan.compositional.fixture import PREDICATES, scene_object_features
from rhan.core.errors import ConfigError
from rhan.storage.base import UploadPolicy, UploadRefused


def _fixture(n=64, seed=7):
    held = select_held_out_combinations(seed, 6)
    scenes = generate_fixture_scenes(n, held, seed=seed)
    plan = build_split_plan(scenes, held, instance_holdout=select_instance_holdout(scenes, held, seed=seed), seed=seed)
    return scenes, held, plan


# ------------------------------------------------------------------------------------------------------------------ splits
def test_split_builder_is_combination_disjoint_and_deterministic():
    scenes, held, plan = _fixture()
    assert validate_split_plan(plan, scenes) == []
    assert all(name in plan.splits for name in ("train", "dev-in", "dev-comp-easy", "dev-comp-hard", "dev-instance"))
    assert plan.splits["train"] and plan.splits["dev-comp-easy"] and plan.splits["dev-comp-hard"]
    by_id = {s.scene_id: s for s in scenes}
    held_set = set(held)
    for name in ("train", "dev-in", "dev-instance"):
        for sid in plan.splits[name]:
            assert not (set(by_id[sid].object_combo_set()) & held_set)
    for sid in plan.splits["dev-comp-easy"]:
        assert len(set(by_id[sid].object_combo_set()) & held_set) == 1
    for sid in plan.splits["dev-comp-hard"]:
        assert len(set(by_id[sid].object_combo_set()) & held_set) >= 2
    _, _, again = _fixture()
    assert again.held_out_combinations_hash == plan.held_out_combinations_hash
    assert again.split_manifest_hash == plan.split_manifest_hash
    assert "sealed" in " ".join(plan.notes).lower() and "not built" in " ".join(plan.notes).lower()


def test_split_validation_catches_a_held_out_combination_in_train():
    scenes, held, plan = _fixture()
    comp_id = plan.splits["dev-comp-easy"][0]
    leaked = dict(plan.splits)
    leaked["dev-comp-easy"] = tuple(x for x in leaked["dev-comp-easy"] if x != comp_id)
    leaked["train"] = tuple(sorted((*leaked["train"], comp_id)))
    bad = replace(plan, splits=leaked)
    issues = validate_split_plan(bad, scenes)
    assert any("held-out combination" in x for x in issues), issues


def test_split_validation_catches_duplicate_scene_assignment():
    scenes, _, plan = _fixture()
    sid = plan.splits["train"][0]
    bad = replace(plan, splits={**plan.splits, "dev-in": (*plan.splits["dev-in"], sid)})
    assert any("two splits" in x for x in validate_split_plan(bad, scenes))


# ------------------------------------------------------------------------------------------------------------------ adapters
def _record(scene_id):
    return {
        "scene_id": scene_id,
        "instance_id": "inst-a",
        "objects": [
            {"id": "A0", "attributes": {"color": "red", "shape": "cube", "material": "metal", "size": "small"},
             "position": [0.2, 0.6], "scale": 0.28},
            {"id": "B1", "attributes": {"color": "blue", "shape": "sphere", "material": "rubber", "size": "large"},
             "position": [0.7, 0.3], "scale": 0.46},
        ],
        "relationships": [
            {"subject": "A0", "predicate": "left_of", "object": "B1"},
            {"subject": "A0", "predicate": "above", "object": "B1"},
        ],
        "views": [{"view_id": "v0"}, {"view_id": "v1"}],
    }


def test_superclevr_and_movic_adapters_read_normalized_local_records(tmp_path):
    for dataset, layout in (("superclevr", "train/scenes.jsonl"), ("movic", "train.jsonl")):
        root = tmp_path / dataset
        p = root / layout
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_record("s1")) + "\n" + json.dumps(_record("s2")) + "\n", encoding="utf-8")
        scenes = load_scene_records(dataset, root, splits=("train",))
        assert [s.scene_id for s in scenes] == ["s1", "s2"] and all(s.split == "train" for s in scenes)
        assert scenes[0].relations == (FixtureRelation("A0", "left_of", "B1"), FixtureRelation("A0", "above", "B1"))
        assert terms_status(dataset)["reviewed"] is False


def test_adapters_reject_duplicate_scene_ids_and_bad_relations_and_reserve_clevrtex(tmp_path):
    root = tmp_path / "superclevr"
    (root / "train").mkdir(parents=True)
    (root / "train" / "scenes.jsonl").write_text(json.dumps(_record("dup")), encoding="utf-8")
    (root / "test").mkdir()
    (root / "test" / "scenes.jsonl").write_text(json.dumps(_record("dup")), encoding="utf-8")
    with pytest.raises(Exception, match="more than once"):
        load_scene_records("superclevr", root, splits=("train", "test"))
    bad = _record("bad")
    bad["relationships"] = [{"subject": "A0", "predicate": "left_of", "object": "missing"}]
    (root / "train" / "scenes.jsonl").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(Exception, match="missing object"):
        load_scene_records("superclevr", root, splits=("train",))
    with pytest.raises(AdapterNotReady):
        load_scene_records("clevrtex", tmp_path)
    with pytest.raises(Exception, match="unknown G12 dataset"):
        terms_status("imagenet")


def test_upload_policy_withholds_derived_artifacts_for_all_g12_datasets():
    pol = UploadPolicy.default()
    for ds in ("superclevr", "movic", "clevrtex"):
        with pytest.raises(UploadRefused):
            pol.check("feature_cache", [ds])


# ------------------------------------------------------------------------------------------------------------------ relation head
def test_relation_head_takes_features_only_and_queries_use_predicted_relations():
    scenes, _, _ = _fixture(n=32)
    scene = scenes[0]
    shuffled = replace(scene, relations=tuple(reversed(scene.relations)))
    assert np.array_equal(scene_object_features(scene), scene_object_features(shuffled)), "features must not read GT relations"
    model = RelationHead()
    x = torch.tensor(scene_object_features(scene)[None], dtype=torch.float32)
    assert tuple(model(x).shape) == (1, len(scene.objects), len(scene.objects), len(PREDICATES))
    targets = relation_targets([scene])
    assert targets.shape == (1, len(scene.objects), len(scene.objects), len(PREDICATES))
    rels = (FixtureRelation("A0", "left_of", "B1"), FixtureRelation("A0", "above", "B1"),
            FixtureRelation("A0", "left_of", "A2"))
    assert answer_query(rels, [("left_of", "B1", "subject"), ("above", "B1", "subject")]) == ["A0"]
    assert answer_query(rels, [("left_of", "A0", "object")]) == ["A2", "B1"]
    with pytest.raises(ConfigError):
        answer_query(rels, [])
    with pytest.raises(ConfigError):
        answer_query(rels, [("left_of", "B1", "sideways")])


def test_relation_head_trains_and_predicts_on_the_fixture():
    scenes, _, _ = _fixture(n=32)
    model = train_relation_head(scenes[:16], steps=30, seed=3)
    pred = predict_matrix(model, scenes[16:20])
    assert pred.shape == (4, 3, 3, len(PREDICATES)) and pred.dtype == np.bool_
    assert np.all(~pred[:, np.arange(3), np.arange(3), :])
    rels = predict_relations(model, scenes[16])
    assert isinstance(rels, tuple)


# ------------------------------------------------------------------------------------------------------------------ baselines
def test_every_learned_baseline_shares_the_same_head_size():
    sizes = {sum(p.numel() for p in SmallHead().parameters())}
    for kind in baseline_names()[1:]:
        assert sizes == {sum(p.numel() for p in SmallHead().parameters())}
        model = train_baseline(kind, _fixture(n=24)[0][:8], steps=2, seed=1)
        assert sum(p.numel() for p in model.parameters()) == next(iter(sizes)), kind


def test_baselines_predict_full_matrices_and_have_equal_param_counts():
    scenes, _, _ = _fixture(n=32)
    train = scenes[:10]
    y = relation_targets(scenes[10:14])
    for kind in baseline_names():
        model = train_baseline(kind, train, steps=5, seed=2)
        pred = predict_baseline(kind, model, scenes[10:14])
        assert pred.shape == y.shape and pred.dtype == np.bool_
        acc = per_scene_accuracy(pred, y)
        assert acc.shape == (4,) and np.all((acc >= 0) & (acc <= 1))
        assert np.all(~pred[:, np.arange(3), np.arange(3), :])


# ------------------------------------------------------------------------------------------------------------------ harness
def test_fixture_harness_is_smoke_only_blocked_and_marks_every_invariant():
    payload = run_fixture_harness(seed=7, n_scenes=48, steps=12, n_boot=80)
    assert payload["scope"] == "smoke" and payload["counts_as_evidence"] is False
    assert payload["primary"]["threshold"] is None and payload["primary"]["verdict"] == "BLOCKED"
    assert payload["gate_report"]["status"] == "BLOCKED" and payload["gate_report"]["counts_as_evidence"] is False
    assert all(v is True for v in payload["invariants"].values()), payload["invariants"]
    assert sum(payload["split_sizes"].values()) == payload["n_scenes"]
    assert payload["best_baseline_selected_on_dev_in"] in baseline_names()
    assert payload["primary"]["metric"] == "comp_hard_accuracy_gain_vs_best_baseline"
    json.dumps(payload, allow_nan=False)


def test_fixture_harness_writes_strict_json(tmp_path):
    out = tmp_path / "g12.json"
    payload = run_fixture_harness(seed=7, n_scenes=32, steps=5, n_boot=40, out_path=out)
    disk = json.loads(out.read_text())
    assert disk["held_out_combinations_hash"] == payload["held_out_combinations_hash"]
    assert disk["counts_as_evidence"] is False
