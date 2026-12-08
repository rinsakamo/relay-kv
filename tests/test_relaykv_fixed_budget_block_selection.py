import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from relaykv import (
    RelayKVBlockCandidate,
    RelayKVFixedBudgetConfig,
    build_relaykv_fixed_budget_block_selection_decision,
    build_relaykv_fixed_budget_working_set_decision,
    build_synthetic_block_candidates,
)


def test_fixed_budget_block_selection_default_synthetic_is_ready() -> None:
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=build_relaykv_fixed_budget_working_set_decision(
            config=RelayKVFixedBudgetConfig(
                total_working_budget_tokens=2048,
                block_size=64,
            )
        ),
        candidates=build_synthetic_block_candidates(num_blocks=64, block_size=64),
        block_size=64,
    )

    assert decision.decision_state == "dry_run_ready"
    assert decision.materialized_working_tokens <= 2048
    assert decision.estimated_working_tokens <= 2048
    assert decision.selected_block_count_by_class["recent"] <= 16
    assert decision.selected_block_count_by_class["anchor"] <= 3
    assert decision.selected_block_count_by_class["retrieved"] <= 13


def test_fixed_budget_block_selection_has_no_duplicate_block_ids_across_classes() -> None:
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=build_relaykv_fixed_budget_working_set_decision(
            config=RelayKVFixedBudgetConfig(
                total_working_budget_tokens=2048,
                block_size=64,
            )
        ),
        candidates=build_synthetic_block_candidates(num_blocks=64, block_size=64),
        block_size=64,
    )

    selected_ids = [
        block_id
        for block_ids in decision.selected_block_ids_by_class.values()
        for block_id in block_ids
    ]
    assert len(selected_ids) == len(set(selected_ids))


def test_fixed_budget_block_selection_recent_only_uses_recent_candidates() -> None:
    candidates = [
        RelayKVBlockCandidate(
            block_id=0,
            token_start=0,
            token_end=64,
            score=10.0,
            is_recent=False,
            is_anchor=True,
            is_retrieval_candidate=True,
        ),
        RelayKVBlockCandidate(
            block_id=1,
            token_start=64,
            token_end=128,
            score=9.0,
            is_recent=False,
            is_anchor=False,
            is_retrieval_candidate=True,
        ),
        RelayKVBlockCandidate(
            block_id=2,
            token_start=128,
            token_end=192,
            score=8.0,
            is_recent=True,
            is_anchor=False,
            is_retrieval_candidate=False,
        ),
    ]
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=build_relaykv_fixed_budget_working_set_decision(
            config=RelayKVFixedBudgetConfig(
                total_working_budget_tokens=512,
                recent_budget_tokens=256,
                anchor_budget_tokens=64,
                retrieved_budget_tokens=64,
                block_size=64,
            )
        ),
        candidates=candidates,
        block_size=64,
    )

    assert decision.selected_block_ids_by_class["recent"] == [2]
    assert 0 not in decision.selected_block_ids_by_class["recent"]
    assert 1 not in decision.selected_block_ids_by_class["recent"]
    assert "recent_budget_underfilled_due_to_recent_candidate_filter" in decision.notes


def test_fixed_budget_block_selection_anchor_only_uses_anchor_candidates() -> None:
    candidates = [
        RelayKVBlockCandidate(
            block_id=0,
            token_start=0,
            token_end=64,
            score=10.0,
            is_recent=False,
            is_anchor=True,
            is_retrieval_candidate=True,
        ),
        RelayKVBlockCandidate(
            block_id=1,
            token_start=64,
            token_end=128,
            score=9.0,
            is_recent=False,
            is_anchor=False,
            is_retrieval_candidate=True,
        ),
        RelayKVBlockCandidate(
            block_id=2,
            token_start=128,
            token_end=192,
            score=8.0,
            is_recent=True,
            is_anchor=False,
            is_retrieval_candidate=False,
        ),
    ]
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=build_relaykv_fixed_budget_working_set_decision(
            config=RelayKVFixedBudgetConfig(
                total_working_budget_tokens=512,
                recent_budget_tokens=64,
                anchor_budget_tokens=192,
                retrieved_budget_tokens=64,
                block_size=64,
            )
        ),
        candidates=candidates,
        block_size=64,
    )

    assert decision.selected_block_ids_by_class["anchor"] == [0]
    assert 1 not in decision.selected_block_ids_by_class["anchor"]
    assert 2 not in decision.selected_block_ids_by_class["anchor"]
    assert "anchor_budget_underfilled_due_to_anchor_candidate_filter" in decision.notes


def test_fixed_budget_block_selection_rejected_and_overflow_are_json_safe() -> None:
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=build_relaykv_fixed_budget_working_set_decision(
            config=RelayKVFixedBudgetConfig(
                total_working_budget_tokens=1024,
                block_size=64,
            )
        ),
        candidates=build_synthetic_block_candidates(num_blocks=32, block_size=64),
        block_size=64,
    )

    summary = decision.summary()
    assert json.loads(json.dumps(summary)) == summary
    assert isinstance(summary["rejected_block_ids"], list)
    assert isinstance(summary["overflow_block_ids"], list)
    assert isinstance(summary["rejection_reason_counts"], dict)


def test_fixed_budget_block_selection_selected_overflow_and_rejected_are_disjoint() -> None:
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=build_relaykv_fixed_budget_working_set_decision(
            config=RelayKVFixedBudgetConfig(
                total_working_budget_tokens=2048,
                block_size=64,
            )
        ),
        candidates=build_synthetic_block_candidates(num_blocks=64, block_size=64),
        block_size=64,
    )

    selected_ids = {
        block_id
        for block_ids in decision.selected_block_ids_by_class.values()
        for block_id in block_ids
    }
    overflow_ids = set(decision.overflow_block_ids)
    rejected_ids = set(decision.rejected_block_ids)
    assert selected_ids.isdisjoint(overflow_ids)
    assert selected_ids.isdisjoint(rejected_ids)


def test_fixed_budget_block_selection_tiny_budget_stays_within_total() -> None:
    fixed_budget_decision = build_relaykv_fixed_budget_working_set_decision(
        config=RelayKVFixedBudgetConfig(
            total_working_budget_tokens=192,
            block_size=64,
        )
    )
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=fixed_budget_decision,
        candidates=build_synthetic_block_candidates(num_blocks=16, block_size=64),
        block_size=64,
    )
    fixed_budget_summary = fixed_budget_decision.summary()

    assert decision.materialized_working_tokens <= 192
    assert (
        decision.selected_block_count_by_class["recent"]
        <= fixed_budget_summary["selected_block_plan"]["recent_block_count"]
    )
    assert (
        decision.selected_block_count_by_class["anchor"]
        <= fixed_budget_summary["selected_block_plan"]["anchor_block_count"]
    )
    assert (
        decision.selected_block_count_by_class["retrieved"]
        <= fixed_budget_summary["selected_block_plan"]["retrieved_block_count"]
    )


def test_fixed_budget_block_selection_candidates_json_path(tmp_path: Path) -> None:
    candidates_path = tmp_path / "candidates.json"
    candidates_path.write_text(
        json.dumps(
            [
                {
                    "block_id": 0,
                    "token_start": 0,
                    "token_end": 64,
                    "score": 10.0,
                    "is_recent": False,
                    "is_anchor": True,
                    "is_retrieval_candidate": True,
                },
                {
                    "block_id": 1,
                    "token_start": 64,
                    "token_end": 128,
                    "score": 9.0,
                    "is_recent": False,
                    "is_anchor": False,
                    "is_retrieval_candidate": True,
                },
                {
                    "block_id": 2,
                    "token_start": 128,
                    "token_end": 192,
                    "score": 8.0,
                    "is_recent": True,
                    "is_anchor": False,
                    "is_retrieval_candidate": False,
                },
            ]
        ),
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    output_path = tmp_path / "block_selection.json"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_relaykv_fixed_budget_block_selection_dry_run.py",
            "--total-working-budget-tokens",
            "192",
            "--block-size",
            "64",
            "--candidates-json",
            str(candidates_path),
            "--output",
            str(output_path),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["decision_state"] == "dry_run_ready"
    assert loaded["selected_block_count_by_class"]["recent"] <= 2


def test_fixed_budget_block_selection_pipeline_style_candidates_json_path(
    tmp_path: Path,
) -> None:
    candidates_path = tmp_path / "pipeline_style_candidates.json"
    candidates_path.write_text(
        json.dumps(
            [
                {
                    "block_id": 0,
                    "start": 0,
                    "end": 64,
                    "score": 0.9,
                    "layer_idx": 0,
                    "is_anchor": True,
                },
                {
                    "block_id": 1,
                    "start": 64,
                    "end": 128,
                    "score": 0.8,
                    "layer_idx": 0,
                    "is_retrieval_candidate": True,
                },
                {
                    "block_id": 2,
                    "start": 128,
                    "end": 192,
                    "score": 0.7,
                    "layer_idx": 0,
                    "is_recent": True,
                },
            ]
        ),
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    output_path = tmp_path / "pipeline_style_block_selection.json"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_relaykv_fixed_budget_block_selection_dry_run.py",
            "--total-working-budget-tokens",
            "512",
            "--block-size",
            "64",
            "--candidates-json",
            str(candidates_path),
            "--output",
            str(output_path),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["decision_state"] == "dry_run_ready"
    assert loaded["selected_block_ids_by_class"]["anchor"] == [0]
    assert loaded["selected_block_ids_by_class"]["recent"] == [2]


def test_fixed_budget_block_selection_candidates_json_missing_required_field_is_readable(
    tmp_path: Path,
) -> None:
    candidates_path = tmp_path / "invalid_candidates.json"
    candidates_path.write_text(
        json.dumps(
            [
                {
                    "block_id": 0,
                    "score": 1.0,
                    "layer_idx": 0,
                }
            ]
        ),
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    output_path = tmp_path / "invalid_block_selection.json"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_relaykv_fixed_budget_block_selection_dry_run.py",
            "--total-working-budget-tokens",
            "512",
            "--block-size",
            "64",
            "--candidates-json",
            str(candidates_path),
            "--output",
            str(output_path),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "row 0" in result.stderr
    assert "token_start" in result.stderr


def test_fixed_budget_block_selection_script_roundtrip(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    output_path = tmp_path / "relaykv_fixed_budget_block_selection.json"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_relaykv_fixed_budget_block_selection_dry_run.py",
            "--total-working-budget-tokens",
            "2048",
            "--block-size",
            "64",
            "--num-blocks",
            "64",
            "--output",
            str(output_path),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["decision_state"] == "dry_run_ready"
    assert loaded["materialized_working_tokens"] <= 2048
    assert loaded["no_kv_materialization"] is True


def test_fixed_budget_selection_preserves_same_block_id_across_layers_and_head_groups() -> None:
    candidates = [
        RelayKVBlockCandidate(
            block_id=7, token_start=0, token_end=64, score=1.0,
            is_recent=True, is_anchor=False, is_retrieval_candidate=False,
            layer_id=0, kv_head_group=0,
        ),
        RelayKVBlockCandidate(
            block_id=7, token_start=0, token_end=64, score=1.0,
            is_recent=True, is_anchor=False, is_retrieval_candidate=False,
            layer_id=1, kv_head_group=0,
        ),
        RelayKVBlockCandidate(
            block_id=7, token_start=0, token_end=64, score=1.0,
            is_recent=True, is_anchor=False, is_retrieval_candidate=False,
            layer_id=1, kv_head_group=1,
        ),
    ]
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=build_relaykv_fixed_budget_working_set_decision(
            config=RelayKVFixedBudgetConfig(
                total_working_budget_tokens=2048,
                recent_budget_tokens=192,
                anchor_budget_tokens=0,
                retrieved_budget_tokens=0,
                block_size=64,
            )
        ),
        candidates=candidates,
        block_size=64,
    )

    assert decision.selected_block_ids_by_class["recent"] == [7, 7, 7]
    assert decision.selected_block_keys_by_class["recent"] == [
        (0, 0, 7), (1, 0, 7), (1, 1, 7)
    ]
    summary = decision.summary()
    assert summary["selected_block_keys_by_class"]["recent"] == [
        {"layer_id": 0, "kv_head_group": 0, "block_id": 7},
        {"layer_id": 1, "kv_head_group": 0, "block_id": 7},
        {"layer_id": 1, "kv_head_group": 1, "block_id": 7},
    ]


def test_fixed_budget_selection_collapses_only_exact_duplicate_identity() -> None:
    candidate = RelayKVBlockCandidate(
        block_id=3, token_start=0, token_end=64, score=1.0,
        is_recent=True, is_anchor=False, is_retrieval_candidate=False,
        layer_id=2, kv_head_group=1,
    )
    decision = build_relaykv_fixed_budget_block_selection_decision(
        fixed_budget_decision=build_relaykv_fixed_budget_working_set_decision(
            config=RelayKVFixedBudgetConfig(
                total_working_budget_tokens=2048,
                recent_budget_tokens=128,
                anchor_budget_tokens=0,
                retrieved_budget_tokens=0,
                block_size=64,
            )
        ),
        candidates=[candidate, candidate],
        block_size=64,
    )

    assert decision.selected_block_ids_by_class["recent"] == [3]
    assert decision.selected_block_keys_by_class["recent"] == [(2, 1, 3)]
    assert "duplicate_block_identity_inputs_collapsed:1" in decision.notes
