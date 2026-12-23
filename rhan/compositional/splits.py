"""G12 combination-disjoint, scene-disjoint split builder and leakage checks.

Rules enforced here (see ``docs/G12_SPEC.md`` section 3):
* every scene belongs to exactly one split;
* a held-out object-attribute combination may not appear in ANY training scene,
  including as a background object;
* ``dev-comp-easy`` has exactly one held-out combination in the scene;
  ``dev-comp-hard`` has two or more held-out combinations in the scene;
* the held-out combination list and the split manifest are hashed.

The sealed test partition is NOT built here: it is fixed at freeze time and
opened once.  A fixture report therefore never touches a sealed partition.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..core.hashing import sha256_obj
from .fixture import PREDICATES, FixtureScene, all_attribute_triples

SPLIT_NAMES = ("train", "dev-in", "dev-comp-easy", "dev-comp-hard", "dev-instance")


@dataclass(frozen=True)
class SplitPlan:
    splits: Dict[str, Tuple[str, ...]]
    held_out_combinations: Tuple[Tuple[str, str, str], ...]
    held_out_combinations_hash: str
    split_manifest_hash: str
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "splits": {k: list(v) for k, v in self.splits.items()},
            "held_out_combinations": [list(t) for t in self.held_out_combinations],
            "held_out_combinations_hash": self.held_out_combinations_hash,
            "split_manifest_hash": self.split_manifest_hash,
            "notes": list(self.notes),
        }


def _rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{int(seed)}:{value}".encode("utf-8")).hexdigest()


def select_held_out_combinations(seed: int = 7, n: int = 6, *,
                                 triples: Optional[Iterable[Tuple[str, str, str]]] = None) -> List[Tuple[str, str, str]]:
    """Deterministically choose object-attribute combinations to hold out."""
    pool = [tuple(t) for t in (triples if triples is not None else all_attribute_triples())]
    pool = sorted(set(pool))
    if not pool:
        raise ValueError("no attribute combinations to hold out")
    k = max(1, min(int(n), len(pool) - 1))
    return sorted(pool, key=lambda t: _rank(seed, "/".join(t)))[:k]


def select_instance_holdout(scenes: Sequence[FixtureScene], held_out_combinations: Sequence[Tuple[str, str, str]],
                            seed: int = 7, fraction: float = 0.25) -> Tuple[str, ...]:
    """Choose object-instance ids for ``dev-instance`` from scenes with allowed combinations."""
    held = {tuple(t) for t in held_out_combinations}
    ids = sorted({iid for s in scenes if not (set(s.object_combo_set()) & held) for iid in s.instance_ids})
    if not ids:
        return ()
    k = max(1, int(round(len(ids) * float(fraction))))
    return tuple(sorted(ids, key=lambda x: _rank(seed, x))[:k])


def build_split_plan(scenes: Sequence[FixtureScene],
                     held_out_combinations: Iterable[Tuple[str, str, str]],
                     *, instance_holdout: Sequence[str] = (), seed: int = 7) -> SplitPlan:
    held = tuple(sorted({tuple(t) for t in held_out_combinations}))
    if not held:
        raise ValueError("held_out_combinations must not be empty")
    held_set = set(held)
    inst_hold = set(instance_holdout)
    splits: Dict[str, List[str]] = {k: [] for k in SPLIT_NAMES}
    seen: set = set()
    for scene in sorted(scenes, key=lambda s: s.scene_id):
        if scene.scene_id in seen:
            raise ValueError(f"duplicate scene id: {scene.scene_id}")
        seen.add(scene.scene_id)
        combos = set(scene.object_combo_set())
        hit = combos & held_set
        if hit:
            splits["dev-comp-hard" if len(hit) >= 2 else "dev-comp-easy"].append(scene.scene_id)
        elif inst_hold & set(scene.instance_ids):
            splits["dev-instance"].append(scene.scene_id)
        else:
            splits["train" if int(_rank(seed, scene.scene_id)[:8], 16) % 100 < 75 else "dev-in"].append(scene.scene_id)
    tuple_splits = {k: tuple(v) for k, v in splits.items()}
    h_hash = sha256_obj([list(t) for t in held])[:32]
    m_hash = sha256_obj({k: list(v) for k, v in tuple_splits.items()})[:32]
    notes = ("sealed test partition is not built here: it is fixed and hashed at freeze time and opened once",)
    return SplitPlan(tuple_splits, held, h_hash, m_hash, notes)


def validate_split_plan(plan: SplitPlan, scenes: Sequence[FixtureScene]) -> List[str]:
    """Return a list of problems (empty means valid).  Executes real checks, never assumes."""
    by_id: Dict[str, FixtureScene] = {}
    problems: List[str] = []
    for s in scenes:
        if s.scene_id in by_id:
            problems.append(f"duplicate scene id: {s.scene_id}")
        by_id[s.scene_id] = s
        ids = set(s.object_ids)
        if len(ids) != len(s.objects):
            problems.append(f"{s.scene_id}: duplicate object id")
        for r in s.relations:
            if r.subject not in ids or r.object not in ids:
                problems.append(f"{s.scene_id}: relation references a missing object: {r}")
            if r.predicate not in PREDICATES:
                problems.append(f"{s.scene_id}: unknown predicate {r.predicate!r}")
    assigned: Dict[str, str] = {}
    for name in SPLIT_NAMES:
        for sid in plan.splits.get(name, ()):
            if sid in assigned:
                problems.append(f"scene {sid} appears in two splits: {assigned[sid]} and {name}")
            assigned[sid] = name
            if sid not in by_id:
                problems.append(f"{name}: unknown scene id {sid}")
    if set(plan.splits) != set(SPLIT_NAMES):
        problems.append(f"unexpected split names: {sorted(set(plan.splits) ^ set(SPLIT_NAMES))}")
    held = set(plan.held_out_combinations)
    for name in ("train", "dev-in", "dev-instance"):
        for sid in plan.splits.get(name, ()):
            s = by_id.get(sid)
            if s is None:
                continue
            leak = set(s.object_combo_set()) & held
            if leak:
                problems.append(f"{name} scene {sid} contains held-out combination(s): {sorted(leak)}")
    for name in ("dev-comp-easy", "dev-comp-hard"):
        for sid in plan.splits.get(name, ()):
            s = by_id.get(sid)
            if s is None:
                continue
            hit = set(s.object_combo_set()) & held
            if name == "dev-comp-easy" and len(hit) != 1:
                problems.append(f"{name} scene {sid} has {len(hit)} held-out combinations, expected 1")
            if name == "dev-comp-hard" and len(hit) < 2:
                problems.append(f"{name} scene {sid} has {len(hit)} held-out combinations, expected >=2")
    if not plan.splits.get("train"):
        problems.append("train split is empty")
    if plan.held_out_combinations_hash != sha256_obj([list(t) for t in plan.held_out_combinations])[:32]:
        problems.append("held-out combination hash does not match the list")
    return problems
