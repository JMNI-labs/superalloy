"""PyO3 smoke and validation tests for crucible.export_multi_rank_ingot (TP=2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import superalloy_crucible as crucible


def _sample_tp2_contract() -> dict:
    return {
        "model_id": "org/test-tp2-pyo3",
        "identity": "test-tp2-pyo3-v1",
        "hardware_identity": "apple10-metal4",
        "execution_abi": 6,
        "model_contract_version": 3,
        "payload_format_version": 2,
        "max_active": 8,
        "max_sequence_tokens": 1024,
        "prefill_chunk_size": 64,
        "page_tokens": 64,
        "completion_token_capacity": 8,
        "vocab": {"vocabulary": 128, "input_vocabulary": 128, "eos_token_ids": [2]},
        "sampling_defaults": {
            "temperature": 1.0,
            "top_k": 32,
            "top_p": 0.95,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        },
        "vision": {
            "feature_slots": 0,
            "features_per_request": 0,
            "max_images": 0,
            "patches_per_feature": 0,
            "patch_capacities": [],
        },
        "frontend": {
            "tools": {"kind": 1},
            "reasoning": {"kind": 1},
            "position_dimensions": 1,
            "assistant_marker": "",
            "message_end_markers": [],
        },
        "cache_geometry": {
            "page_tokens": 64,
            "planes": [{"name": "kv.L0.k", "unit_bytes": 4096}],
            "row_plane_name": "state.continuation_pool",
            "row_bytes": 256,
        },
        "continuation": {
            "row_bytes": 256,
            "state_rows_per_request": 1,
            "regions": [{"name": "state", "offset_bytes": 0, "size_bytes": 256}],
        },
        "graphs": [
            {
                "name": "decode_b1",
                "kind": "decode",
                "batch_capacity": 1,
                "token_capacity": 1,
                "prefill_capacity": 0,
                "packed_token_capacity": 1,
                "state_rows_per_request": 1,
                "inputs": [
                    {"allocation_id": 10, "byte_offset": 0, "source": 21, "indexing": 1},
                    {"allocation_id": 11, "byte_offset": 0, "source": 22, "indexing": 1},
                ],
            }
        ],
        "allocations": [
            {"id": 1, "name": "w.shared", "storage_class": "persistent_weights", "nbytes": 4096, "alignment": 16384, "tensor_name": "w.shared"},
            {"id": 2, "name": "w.sharded", "storage_class": "persistent_weights", "nbytes": 4096, "alignment": 16384, "tensor_name": "w.sharded"},
            {"id": 3, "name": "coll.src", "storage_class": "retained_storage", "nbytes": 4096, "alignment": 16384},
            {"id": 4, "name": "coll.dst", "storage_class": "retained_storage", "nbytes": 4096, "alignment": 16384},
            {"id": 10, "name": "executor.frame_index", "storage_class": "retained_storage", "nbytes": 256, "alignment": 256},
            {"id": 11, "name": "executor.submission_sequence", "storage_class": "retained_storage", "nbytes": 256, "alignment": 256},
            {"id": 12, "name": "state.continuation_pool", "storage_class": "retained_storage", "nbytes": 0, "alignment": 256, "sizing": {"group": "state_rows", "unit_bytes": 256, "maximum": 16}},
            {"id": 13, "name": "kv.L0.k", "storage_class": "retained_storage", "nbytes": 0, "alignment": 16384, "sizing": {"group": "kv_pages", "unit_bytes": 4096, "maximum": 16}},
        ],
    }


def _sample_bundle(barrier_before: int = 0) -> str:
    return json.dumps(
        {
            "version": 1,
            "pipelines": [],
            "programs": [
                {
                    "name": "decode_b1",
                    "ops": [
                        {
                            "op": "collective",
                            "kind": "all_reduce_sum",
                            "dtype": "bf16",
                            "src_allocation_id": 3,
                            "src_offset": 0,
                            "dst_allocation_id": 4,
                            "dst_offset": 0,
                            "byte_len": 4096,
                            "dst_byte_len": 4096,
                            "barrier_before": barrier_before,
                        }
                    ],
                }
            ],
        }
    )


def test_pyo3_export_multi_rank_ingot_roundtrip_and_guards(tmp_path: Path):
    """Verify PyO3 export_multi_rank_ingot PyBuffer pinning, dedup, rank-0/rank-1 load, and validation guards."""
    if not hasattr(crucible, "export_multi_rank_ingot"):
        pytest.skip("installed crucible wheel does not expose export_multi_rank_ingot")

    contract = _sample_tp2_contract()
    shared = np.full((4096,), 0x5A, dtype=np.uint8)
    shard0 = np.full((4096,), 0x11, dtype=np.uint8)
    shard1 = np.full((4096,), 0x22, dtype=np.uint8)
    bundle_json = _sample_bundle(barrier_before=0)

    archive_path = tmp_path / "noop.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {
                "name": "tp2_noop",
                "label": "tp2_noop",
                "source_utf8": "#include <metal_stdlib>\nusing namespace metal;\n[[kernel]] void tp2_noop(uint gid [[thread_position_in_grid]]) {}\n",
                "include_dir": None,
                "req_threads_x": 32,
                "support_icb": False,
            }
        ],
        str(archive_path),
    )

    ranks = [
        {"rank": 0, "payloads": {"w.shared": shared, "w.sharded": shard0}, "archive_path": str(archive_path), "program_bundle_json": bundle_json},
        {"rank": 1, "payloads": {"w.shared": shared, "w.sharded": shard1}, "archive_path": str(archive_path), "program_bundle_json": bundle_json},
    ]

    out_dir = tmp_path / "tp2_pyo3"
    report = dict(
        crucible.export_multi_rank_ingot(
            json.dumps(contract),
            ranks,
            str(out_dir),
            "directory",
            None,
            "superalloy-test",
        )
    )
    assert report["deployment_id"] == "apple10-metal4-tp2"
    assert (out_dir / "weights/w.shared.safetensors").is_file()
    assert (out_dir / "weights/rank-0/w.sharded.safetensors").is_file()
    assert (out_dir / "weights/rank-1/w.sharded.safetensors").is_file()

    vrep = dict(crucible.verify_ingot(str(out_dir), report["public_key_hex"]))
    assert vrep["verified"] is True
    assert vrep["deployments"][0]["tensor_parallel"] == 2
    assert [r["rank"] for r in vrep["deployments"][0]["ranks"]] == [0, 1]

    # Verify rank-0 and rank-1 materialize their own sharded buffers in QualificationReplay
    if hasattr(crucible, "QualificationReplay"):
        r0 = crucible.QualificationReplay.from_ingot(str(out_dir), report["public_key_hex"], None, 0)
        r1 = crucible.QualificationReplay.from_ingot(str(out_dir), report["public_key_hex"], None, 1)
        assert r0.read_buffer(1, 0, 16) == bytes([0x5A] * 16)
        assert r1.read_buffer(1, 0, 16) == bytes([0x5A] * 16)
        assert r0.read_buffer(2, 0, 16) == bytes([0x11] * 16)
        assert r1.read_buffer(2, 0, 16) == bytes([0x22] * 16)

    # Validation guard: barrier_before != 0 rejected at export time
    bad_ranks = [
        {"rank": 0, "payloads": {"w.shared": shared, "w.sharded": shard0}, "program_bundle_json": _sample_bundle(2)},
        {"rank": 1, "payloads": {"w.shared": shared, "w.sharded": shard1}, "program_bundle_json": _sample_bundle(2)},
    ]
    with pytest.raises(ValueError, match="barrier_before=0"):
        crucible.export_multi_rank_ingot(json.dumps(contract), bad_ranks, str(tmp_path / "bad_b"), "directory")
