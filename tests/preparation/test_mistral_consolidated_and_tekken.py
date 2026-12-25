"""Tests for consolidated safetensors, BF16+qscale MXFP8, and Tekken v15 -> HF tokenizer conversion."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smelt.preparation.loaders import (
    TEKKEN_V15_REQUIRED_SPECIAL_TOKENS,
    CheckpointFormat,
    MistralConsolidatedLoader,
    PackedMxfp8Weight,
    convert_tekken_v15_to_hf_tokenizer,
    dequantize_mxfp8_fp64,
    inspect_checkpoint,
    is_mistral_consolidated_checkpoint,
    open_mistral_consolidated,
    quantize_bf16_with_qscale_to_mxfp8,
    validate_tekken_v15_special_tokens,
)
from smelt.preparation.loaders.quant_pack import f32_to_bf16_u16
from smelt.preparation.persistent import CheckpointContractError


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    payload = bytearray()
    for name, (dtype, shape, raw_bytes) in tensors.items():
        start = len(payload)
        payload.extend(raw_bytes)
        end = len(payload)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload)


def _build_synthetic_tekken_v15(
    path: Path,
    *,
    num_special: int = 1000,
    extra_bpe_tokens: list[bytes] | None = None,
    override_think_special: bool | None = None,
) -> Path:
    special_entries: list[dict[str, Any]] = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 32, "token_str": "[ARGS]", "is_control": True},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": True},
        {
            "rank": 34,
            "token_str": "[THINK]",
            "is_control": False if override_think_special is None else override_think_special,
        },
        {
            "rank": 35,
            "token_str": "[/THINK]",
            "is_control": False if override_think_special is None else override_think_special,
        },
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
    ]

    bpe_entries: list[dict[str, Any]] = []
    for byte in range(256):
        bpe_entries.append(
            {
                "rank": byte,
                "token_bytes": base64.b64encode(bytes([byte])).decode("ascii"),
            }
        )
    merged = extra_bpe_tokens if extra_bpe_tokens is not None else [b"he", b"ll", b"lo", b"hel", b"hello", b" world"]
    for idx, tok_bytes in enumerate(merged, start=256):
        bpe_entries.append(
            {
                "rank": idx,
                "token_bytes": base64.b64encode(tok_bytes).decode("ascii"),
            }
        )

    payload = {
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "default_vocab_size": num_special + len(bpe_entries),
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "special_tokens": special_entries,
        "vocab": bpe_entries,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_sharded_consolidated_checkpoint_detection_and_header_only_inspection(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "consolidated_model"
    ckpt_dir.mkdir()

    params = {
        "dim": 64,
        "n_layers": 2,
        "vocab_size": 1262,
        "quantization": {
            "qformat_weight": "fp8_e4m3",
            "use_ue8m0_for_qscales": True,
            "block_size_in": 32,
        },
    }
    (ckpt_dir / "params.json").write_text(json.dumps(params), encoding="utf-8")
    _build_synthetic_tekken_v15(ckpt_dir / "tekken.json")

    w0_bf16 = f32_to_bf16_u16(np.linspace(-2.0, 2.0, 4 * 64, dtype=np.float32).reshape(4, 64))
    s0_f32 = np.array([[0.25, 0.5], [1.0, 0.125], [2.0, 0.5], [0.0, 1.0]], dtype=np.float32)
    norm_f32 = np.ones((64,), dtype=np.float32)

    shard1 = ckpt_dir / "consolidated-00001-of-00002.safetensors"
    shard2 = ckpt_dir / "consolidated-00002-of-00002.safetensors"

    _write_safetensors(
        shard1,
        {
            "layers.0.linear.weight": ("BF16", (4, 64), w0_bf16.tobytes()),
            "layers.0.linear.qscale_weight": ("F32", (4, 2), s0_f32.tobytes()),
        },
        metadata={"format": "pt"},
    )
    _write_safetensors(
        shard2,
        {
            "norm.weight": ("F32", (64,), norm_f32.tobytes()),
        },
        metadata={"format": "pt"},
    )
    total_payload = w0_bf16.nbytes + s0_f32.nbytes + norm_f32.nbytes
    index = {
        "metadata": {"total_size": total_payload},
        "weight_map": {
            "layers.0.linear.weight": shard1.name,
            "layers.0.linear.qscale_weight": shard1.name,
            "norm.weight": shard2.name,
        },
    }
    (ckpt_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )

    assert is_mistral_consolidated_checkpoint(ckpt_dir)
    assert is_mistral_consolidated_checkpoint(ckpt_dir / "consolidated.safetensors.index.json")
    assert not is_mistral_consolidated_checkpoint(tmp_path)

    inspection = inspect_checkpoint(ckpt_dir)
    assert inspection.format == CheckpointFormat.MISTRAL_CONSOLIDATED
    assert inspection.root == ckpt_dir
    assert inspection.files == (shard1.resolve(), shard2.resolve())
    assert inspection.tensor_count == 3
    assert inspection.total_payload_bytes == total_payload
    assert inspection.config["dim"] == 64
    assert "params.json" in inspection.auxiliary_files
    assert "tekken.json" in inspection.auxiliary_files

    with open_mistral_consolidated(ckpt_dir) as loader:
        assert isinstance(loader, MistralConsolidatedLoader)
        assert loader.root == ckpt_dir
        assert loader.params["n_layers"] == 2
        assert loader.tekken_path == ckpt_dir / "tekken.json"
        assert loader.shard_files == (shard1.resolve(), shard2.resolve())
        # Header-only scan must not open any mmaps before tensor read.
        assert len(loader._mmaps) == 0
        metas = list(loader.iter_tensor_meta())
        assert len(metas) == 3
        assert len(loader._mmaps) == 0
        assert loader.has_tensor("layers.0.linear.weight")
        assert not loader.has_tensor("missing.tensor")
        assert loader.total_payload_bytes() == total_payload

        raw_bytes = loader.read_tensor_bytes("layers.0.linear.weight")
        assert raw_bytes == w0_bf16.tobytes()

        arr_u16 = loader.read_tensor_numpy("layers.0.linear.weight")
        assert arr_u16.dtype == np.uint16
        np.testing.assert_array_equal(arr_u16, w0_bf16)

        arr_f32 = loader.read_tensor_numpy("layers.0.linear.qscale_weight")
        assert arr_f32.dtype == np.float32
        np.testing.assert_array_equal(arr_f32, s0_f32)

        arr_norm = loader.read_tensor_numpy("norm.weight")
        np.testing.assert_array_equal(arr_norm, norm_f32)


def test_single_file_consolidated_and_invalid_params_rejected(tmp_path: Path) -> None:
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    (single_dir / "params.json").write_text(json.dumps({"dim": 32}), encoding="utf-8")
    vec = np.arange(32, dtype=np.float32)
    _write_safetensors(
        single_dir / "consolidated.safetensors",
        {"emb.weight": ("F32", (32,), vec.tobytes())},
    )
    assert is_mistral_consolidated_checkpoint(single_dir)
    info = inspect_checkpoint(single_dir)
    assert info.format == CheckpointFormat.MISTRAL_CONSOLIDATED
    assert info.tensor_count == 1
    with open_mistral_consolidated(single_dir) as loader:
        assert loader.tekken_path is None
        np.testing.assert_array_equal(loader.read_tensor_numpy("emb.weight"), vec)

    # Non-dict params.json must fail closed with CheckpointContractError.
    bad_dir = tmp_path / "bad_params"
    bad_dir.mkdir()
    (bad_dir / "params.json").write_text("[1, 2, 3]", encoding="utf-8")
    _write_safetensors(
        bad_dir / "consolidated.safetensors",
        {"emb.weight": ("F32", (32,), vec.tobytes())},
    )
    with pytest.raises(CheckpointContractError, match="expected a JSON object"):
        open_mistral_consolidated(bad_dir)


def test_quantize_bf16_with_qscale_to_mxfp8_roundtrip_zero_scale_and_validation() -> None:
    rng = np.random.default_rng(42)
    n_rows, k_cols = 8, 96  # 3 groups of 32
    # Exact powers of two including sub-1, 1, >1, and an exact zero scale block.
    exps = np.array(
        [
            [-4, 0, 2],
            [-2, -1, 1],
            [0, 3, -5],
            [-3, 1, 0],
            [2, -2, -4],
            [0, 0, 0],
            [-1, 2, -3],
            [1, -6, 0],
        ],
        dtype=np.int32,
    )
    qscale = np.ldexp(np.ones_like(exps, dtype=np.float32), exps).astype(np.float32)
    qscale[3, 1] = np.float32(0.0)  # Exact zero scale block

    # Construct BF16 weights whose divided values lie comfortably in [-448, 448],
    # plus one row that tests clamping to +/-448.
    raw_scaled = rng.uniform(-12.0, 12.0, size=(n_rows, k_cols // 32, 32)).astype(np.float32)
    raw_scaled[0, 0, 0] = 600.0  # Will clamp to +448.0 * qscale[0, 0]
    raw_scaled[0, 0, 1] = -700.0  # Will clamp to -448.0 * qscale[0, 0]
    raw_scaled[3, 1, :] = 5.0  # Non-zero weight under zero scale -> quantized to 0

    w_f32 = (raw_scaled * np.where(qscale == 0.0, 1.0, qscale)[..., None]).reshape(n_rows, k_cols)
    w_bf16 = f32_to_bf16_u16(w_f32)

    packed = quantize_bf16_with_qscale_to_mxfp8(w_bf16, qscale)
    assert isinstance(packed, PackedMxfp8Weight)
    assert packed.shape == (n_rows, k_cols)
    assert packed.group_size == 32
    assert packed.weights_fp8_u8.dtype == np.uint8
    assert packed.weights_fp8_u8.shape == (n_rows, k_cols)
    assert packed.scales_ue8m0_u8.dtype == np.uint8
    assert packed.scales_ue8m0_u8.shape == (n_rows, k_cols // 32)

    # Check UE8M0 biased-127 exponents and exact zero scale mapping to 0.
    expected_e8m0 = (exps + 127).astype(np.uint8)
    expected_e8m0[3, 1] = 0
    np.testing.assert_array_equal(packed.scales_ue8m0_u8, expected_e8m0)
    assert np.all(packed.weights_fp8_u8[3, 32:64] == 0)

    deq = dequantize_mxfp8_fp64(packed)
    assert deq.dtype == np.float64
    assert deq.shape == (n_rows, k_cols)
    # Zero-scale block dequantizes to exact 0.0
    np.testing.assert_array_equal(deq[3, 32:64], np.zeros(32, dtype=np.float64))
    # Clamped entries hit exact +/-448 * qscale[0, 0]
    assert deq[0, 0] == pytest.approx(448.0 * float(qscale[0, 0]), rel=0.0, abs=0.0)
    assert deq[0, 1] == pytest.approx(-448.0 * float(qscale[0, 0]), rel=0.0, abs=0.0)

    # Interior values match BF16 input within FP8 E4M3FN precision (<= 1/16 relative step = 6.25% + tie).
    mask = np.ones((n_rows, k_cols), dtype=bool)
    mask[0, 0] = False
    mask[0, 1] = False
    mask[3, 32:64] = False
    ref_bf16 = (w_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    rel_err = np.abs(deq[mask] - ref_bf16[mask]) / np.maximum(np.abs(ref_bf16[mask]), 1e-6)
    assert float(np.max(rel_err)) <= 0.065

    # Reject non-power-of-two scale (mantissa != 0)
    bad_non_pow2 = qscale.copy()
    bad_non_pow2[0, 0] = np.float32(1.5)
    with pytest.raises(ValueError, match="powers of two"):
        quantize_bf16_with_qscale_to_mxfp8(w_bf16, bad_non_pow2)

    # Reject NaN scale
    bad_nan = qscale.copy()
    bad_nan[0, 0] = np.float32(np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        quantize_bf16_with_qscale_to_mxfp8(w_bf16, bad_nan)

    # Reject Inf scale
    bad_inf = qscale.copy()
    bad_inf[0, 0] = np.float32(np.inf)
    with pytest.raises(ValueError, match="non-finite"):
        quantize_bf16_with_qscale_to_mxfp8(w_bf16, bad_inf)

    # Reject negative power-of-two scale
    bad_neg = qscale.copy()
    bad_neg[0, 0] = np.float32(-0.5)
    with pytest.raises(ValueError, match="negative"):
        quantize_bf16_with_qscale_to_mxfp8(w_bf16, bad_neg)

    # Reject K not divisible by 32
    with pytest.raises(ValueError, match="K % 32"):
        quantize_bf16_with_qscale_to_mxfp8(
            np.zeros((2, 48), dtype=np.uint16), np.ones((2, 1), dtype=np.float32)
        )


def test_tekken_v15_to_hf_tokenizer_conversion_and_special_flags(tmp_path: Path) -> None:
    tekken_path = _build_synthetic_tekken_v15(tmp_path / "tekken.json")
    out_path = tmp_path / "out" / "tokenizer.json"

    tok_obj = convert_tekken_v15_to_hf_tokenizer(tekken_path, output_path=out_path)
    assert out_path.is_file()
    raw_compact = out_path.read_text(encoding="utf-8")
    assert "\n  " not in raw_compact
    assert json.loads(raw_compact) == tok_obj

    pretty_path = tmp_path / "out" / "tokenizer_pretty.json"
    convert_tekken_v15_to_hf_tokenizer(tekken_path, output_path=pretty_path, pretty=True)
    raw_pretty = pretty_path.read_text(encoding="utf-8")
    assert "\n  " in raw_pretty
    assert json.loads(raw_pretty) == tok_obj

    # Validate required special token IDs and `special` flags!
    validate_tekken_v15_special_tokens(tok_obj)

    added_by_id = {entry["id"]: entry for entry in tok_obj["added_tokens"]}
    assert len(added_by_id) == 1000
    # Unfilled slots padded as `<SPECIAL_{rank}>` with special=True
    assert added_by_id[14]["content"] == "<SPECIAL_14>"
    assert added_by_id[14]["special"] is True
    assert added_by_id[999]["content"] == "<SPECIAL_999>"
    assert added_by_id[999]["special"] is True

    # CRITICAL: [THINK] (34) and [/THINK] (35) MUST have special=False; control tokens special=True.
    for token_str, (expected_id, expected_special) in TEKKEN_V15_REQUIRED_SPECIAL_TOKENS.items():
        assert added_by_id[expected_id]["content"] == token_str
        assert added_by_id[expected_id]["special"] is expected_special
        assert tok_obj["model"]["vocab"][token_str] == expected_id

    # Verify base byte ranks 1000..1255 map via GPT-2 ByteLevel alphabet
    vocab = tok_obj["model"]["vocab"]
    assert vocab["!"] == 1000 + ord("!")
    assert vocab["\u0120"] == 1000 + ord(" ")  # Space -> 'Ġ'
    assert vocab["\u010A"] == 1000 + ord("\n")  # Newline -> 'Ċ'

    # Verify BPE merges reconstructed cleanly in rank order
    merges = tok_obj["model"]["merges"]
    assert ["h", "e"] in merges
    assert ["l", "l"] in merges
    assert ["he", "l"] in merges
    assert ["hel", "lo"] in merges
    assert ["\u0120", "w"] not in merges  # "w" + "orld" isn't in synthetic vocab, only base bytes + " world"
    assert merges.index(["h", "e"]) < merges.index(["he", "l"]) < merges.index(["hel", "lo"])

    # Verify Split + ByteLevel pre-tokenizer and ByteLevel decoder config
    pre_tok = tok_obj["pre_tokenizer"]
    assert pre_tok["type"] == "Sequence"
    assert pre_tok["pretokenizers"][0]["type"] == "Split"
    assert pre_tok["pretokenizers"][0]["behavior"] == "Isolated"
    assert pre_tok["pretokenizers"][1] == {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    assert tok_obj["decoder"] == {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }

    # Verify validate_tekken_v15_special_tokens rejects misconfigured [THINK] special=True
    bad_tekken = _build_synthetic_tekken_v15(
        tmp_path / "bad_tekken.json", override_think_special=True
    )
    bad_obj = convert_tekken_v15_to_hf_tokenizer(bad_tekken)
    with pytest.raises(ValueError, match=r"\[THINK\].*special=False"):
        validate_tekken_v15_special_tokens(bad_obj)

    # Optional round-trip check if HuggingFace `tokenizers` is installed in the test environment.
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
    except ImportError:
        Tokenizer = None
    if Tokenizer is not None:
        hf_tok = Tokenizer.from_str(json.dumps(tok_obj))
        runner = hf_tok.compile() if hasattr(hf_tok, "compile") and not hasattr(hf_tok, "encode") else hf_tok
        ids = runner.encode("[INST][THINK]hello[/THINK][/INST]", add_special_tokens=False).ids
        assert ids[0] == 3
        assert ids[1] == 34
        assert ids[-2] == 35
        assert ids[-1] == 4
        # skip_special_tokens=True strips [INST]/[/INST] while preserving [THINK]/[/THINK]!
        decoded_skip = runner.decode(ids, skip_special_tokens=True)
        assert "[THINK]" in decoded_skip and "[/THINK]" in decoded_skip
        assert "[INST]" not in decoded_skip and "[/INST]" not in decoded_skip


def test_indexed_consolidated_rejects_unindexed_extra_tensors_and_module_exported(
    tmp_path: Path,
) -> None:
    import smelt.preparation.loaders as loaders_pkg

    assert "mistral_consolidated" in loaders_pkg.__all__
    assert hasattr(loaders_pkg, "mistral_consolidated")

    ckpt_dir = tmp_path / "extra_tensor_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "params.json").write_text(json.dumps({"dim": 32}), encoding="utf-8")
    v = np.ones((32,), dtype=np.float32)
    shard = ckpt_dir / "consolidated-00001-of-00001.safetensors"
    _write_safetensors(
        shard,
        {
            "indexed.weight": ("F32", (32,), v.tobytes()),
            "sneaky.unindexed.weight": ("F32", (32,), v.tobytes()),
        },
    )
    index = {
        "metadata": {"total_size": v.nbytes * 2},
        "weight_map": {"indexed.weight": shard.name},
    }
    (ckpt_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    with pytest.raises(CheckpointContractError, match="unindexed tensor"):
        open_mistral_consolidated(ckpt_dir)
