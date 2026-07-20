"""Formal corpus-v1 tokenizer training and deterministic full-step unit packing."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping
import zipfile

import numpy as np
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from .config import canonical_json_bytes, sha256_file
from .corpus_v1 import ORBIT_FAMILIES


DOMAIN_ORDER = (
    "general_english_natural",
    "code",
    "mathematics",
    "tslc",
    "exodus_orbit_worlds",
)
DOMAIN_FOR_FAMILY = {
    "general_english": "general_english_natural",
    "code": "code",
    "mathematics": "mathematics",
    "tslc": "tslc",
    **{family: "exodus_orbit_worlds" for family in ORBIT_FAMILIES},
}


def train_formal_tokenizer(
    records: Iterable[Mapping[str, Any]],
    config: Mapping[str, Any],
    destination: str | Path,
) -> dict[str, Any]:
    tokenizer_config = config["tokenizer"]
    train_text = [
        record["text"]
        for record in sorted(records, key=lambda item: item["record_id"])
        if record["split"] == "train"
    ]
    if not train_text:
        raise ValueError("Formal tokenizer needs allowed training text")
    backend = Tokenizer(models.BPE(unk_token=tokenizer_config["unk_token"]))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=True
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(tokenizer_config["vocab_size"]),
        min_frequency=int(tokenizer_config["min_frequency"]),
        special_tokens=list(tokenizer_config["special_tokens"]),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator(train_text, trainer=trainer, length=len(train_text))
    if backend.get_vocab_size(with_added_tokens=True) != int(
        tokenizer_config["vocab_size"]
    ):
        raise RuntimeError("Formal BPE did not reach the frozen vocabulary size")
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output.parent, suffix=".json", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        backend.save(str(temporary), pretty=True)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(output),
        "sha256": sha256_file(output),
        "vocab_size": backend.get_vocab_size(with_added_tokens=True),
        "training_records": len(train_text),
        "training_text_sha256": __import__("hashlib").sha256(
            b"".join(text.encode("utf-8") + b"\0" for text in train_text)
        ).hexdigest(),
        "settings": {
            **dict(tokenizer_config),
            "initial_alphabet": "ByteLevel.alphabet",
        },
    }


def fragmentation_by_domain(
    records: Iterable[Mapping[str, Any]], backend: Tokenizer
) -> dict[str, Any]:
    totals: dict[str, dict[str, int]] = {
        domain: {"records": 0, "characters": 0, "tokens": 0, "unknown_tokens": 0}
        for domain in DOMAIN_ORDER
    }
    unknown = backend.token_to_id("[UNK]")
    for record in records:
        domain = DOMAIN_FOR_FAMILY[record["semantic_family"]]
        ids = backend.encode(record["text"]).ids
        totals[domain]["records"] += 1
        totals[domain]["characters"] += len(record["text"])
        totals[domain]["tokens"] += len(ids)
        totals[domain]["unknown_tokens"] += sum(token == unknown for token in ids)
    return {
        domain: {
            **values,
            "tokens_per_character": (
                values["tokens"] / values["characters"]
                if values["characters"]
                else None
            ),
            "characters_per_token": (
                values["characters"] / values["tokens"] if values["tokens"] else None
            ),
        }
        for domain, values in totals.items()
    }


def _answer_token_index(text: str, backend: Tokenizer) -> tuple[list[int], int | None]:
    encoding = backend.encode(text)
    ids = encoding.ids
    if " [SEP] " not in text:
        return ids, None
    response_start = text.rindex(" [SEP] ") + len(" [SEP] ")
    marker = '"answer":"'
    marker_start = text.find(marker, response_start)
    if marker_start < 0:
        return ids, None
    answer_start = marker_start + len(marker)
    for index, (start, end) in enumerate(encoding.offsets):
        if start <= answer_start < end or start == answer_start:
            return ids, index
    raise ValueError("Tokenizer offsets do not cover serialized answer")


@dataclass(frozen=True)
class EncodedRow:
    input_ids: np.ndarray
    labels: np.ndarray
    answer_position: int
    verifier_target: int
    tension_target: float
    record_id: str


def _repeat_row(
    record: Mapping[str, Any], backend: Tokenizer, sequence_length: int
) -> EncodedRow:
    ids, answer_token = _answer_token_index(record["text"], backend)
    needed = sequence_length + 1
    if len(ids) < 2:
        raise ValueError(f"Record tokenization is too short: {record['record_id']}")
    has_auxiliary = record["target_labels"]["verifier_class"] is not None
    if has_auxiliary and len(ids) > needed:
        raise ValueError(
            f"Auxiliary task exceeds context ({len(ids)}>{needed}): "
            f"{record['record_id']}"
        )
    repetitions = math.ceil(needed / len(ids))
    expanded = (ids * repetitions)[:needed]
    answer_position = -1
    if answer_token is not None and has_auxiliary:
        candidates = [
            answer_token - 1 + repetition * len(ids)
            for repetition in range(repetitions)
            if 0 <= answer_token - 1 + repetition * len(ids) < sequence_length
        ]
        if not candidates:
            raise ValueError(f"No causal answer position: {record['record_id']}")
        answer_position = candidates[-1]
    labels = np.asarray(expanded[1:], dtype=np.int32)
    input_ids = np.asarray(expanded[:-1], dtype=np.int32)
    return EncodedRow(
        input_ids=input_ids,
        labels=labels,
        answer_position=answer_position,
        verifier_target=(
            int(record["target_labels"]["verifier_class"])
            if has_auxiliary
            else -100
        ),
        tension_target=(
            float(record["target_labels"]["tension"])
            if record["target_labels"]["tension"] is not None
            else float("nan")
        ),
        record_id=record["record_id"],
    )


def _window_rows(
    record: Mapping[str, Any], backend: Tokenizer, sequence_length: int
) -> list[EncodedRow]:
    ids = backend.encode(record["text"]).ids
    needed = sequence_length + 1
    if len(ids) < needed:
        ids = (ids * math.ceil(needed / len(ids)))[:needed]
        windows = [ids]
    else:
        starts = list(range(0, max(1, len(ids) - 1), sequence_length))
        windows = []
        for start in starts:
            window = ids[start : start + needed]
            if len(window) < needed:
                window = (window + ids * math.ceil((needed - len(window)) / len(ids)))[
                    :needed
                ]
            windows.append(window)
    return [
        EncodedRow(
            input_ids=np.asarray(window[:-1], dtype=np.int32),
            labels=np.asarray(window[1:], dtype=np.int32),
            answer_position=-1,
            verifier_target=-100,
            tension_target=float("nan"),
            record_id=record["record_id"],
        )
        for window in windows
    ]


@dataclass(frozen=True)
class UnitSpec:
    domain: str
    left: EncodedRow
    right: EncodedRow
    relationship: str


def _pair_sequential(rows: list[EncodedRow], domain: str) -> list[UnitSpec]:
    if not rows:
        raise ValueError(f"No train rows for domain {domain}")
    return [
        UnitSpec(domain, rows[index], rows[(index + 1) % len(rows)], "none")
        for index in range(0, len(rows), 2)
    ]


def build_unit_specs(
    records: Iterable[Mapping[str, Any]],
    backend: Tokenizer,
    sequence_length: int,
    *,
    split: str = "train",
) -> list[UnitSpec]:
    selected = [record for record in records if record["split"] == split]
    by_id = {record["record_id"]: record for record in selected}
    units: list[UnitSpec] = []
    for domain in ("general_english_natural", "code"):
        rows: list[EncodedRow] = []
        for record in sorted(
            (
                item
                for item in selected
                if DOMAIN_FOR_FAMILY[item["semantic_family"]] == domain
            ),
            key=lambda item: item["record_id"],
        ):
            rows.extend(_window_rows(record, backend, sequence_length))
        units.extend(_pair_sequential(rows, domain))

    for domain, families in (
        ("mathematics", {"mathematics"}),
        ("tslc", {"tslc"}),
        ("exodus_orbit_worlds", set(ORBIT_FAMILIES)),
    ):
        domain_records = [
            item for item in selected if item["semantic_family"] in families
        ]
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for record in domain_records:
            groups.setdefault(record["semantic_task_id"], []).append(record)
        for task_id in sorted(groups):
            group = {record["record_id"].rsplit(":", 1)[-1]: record for record in groups[task_id]}
            canonical = next(
                (
                    record
                    for record in groups[task_id]
                    if record["transformation_type"] == "canonical"
                    and record["intervention_type"] == "direct"
                ),
                None,
            )
            lexical = next(
                (
                    record
                    for record in groups[task_id]
                    if record["transformation_type"] == "lexical_contrast"
                    and record["intervention_type"] == "direct"
                ),
                None,
            )
            if canonical is None or lexical is None:
                raise ValueError(f"Task lacks train orbit pair: {task_id}")
            units.append(
                UnitSpec(
                    domain,
                    _repeat_row(canonical, backend, sequence_length),
                    _repeat_row(lexical, backend, sequence_length),
                    "orbit",
                )
            )
            decomposed = next(
                (
                    record
                    for record in groups[task_id]
                    if record["intervention_type"] == "cheap_decomposition"
                ),
                None,
            )
            if decomposed is not None:
                units.append(
                    UnitSpec(
                        domain,
                        _repeat_row(canonical, backend, sequence_length),
                        _repeat_row(decomposed, backend, sequence_length),
                        "decomposition",
                    )
                )
            interventions = sorted(
                (
                    record
                    for record in groups[task_id]
                    if record["intervention_type"]
                    in {"repair", "regression", "schema_control"}
                ),
                key=lambda item: item["record_id"],
            )
            for index in range(0, len(interventions), 2):
                left = interventions[index]
                right = interventions[(index + 1) % len(interventions)]
                units.append(
                    UnitSpec(
                        domain,
                        _repeat_row(left, backend, sequence_length),
                        _repeat_row(right, backend, sequence_length),
                        "intervention",
                    )
                )
    if set(by_id) != {record["record_id"] for record in selected}:
        raise AssertionError("Train record index changed during unit construction")
    return units


def arrays_from_units(units: Iterable[UnitSpec]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    unit_list = sorted(
        units,
        key=lambda unit: (
            DOMAIN_ORDER.index(unit.domain),
            unit.left.record_id,
            unit.right.record_id,
            unit.relationship,
        ),
    )
    record_ids = sorted(
        {row.record_id for unit in unit_list for row in (unit.left, unit.right)}
    )
    record_index = {record_id: index for index, record_id in enumerate(record_ids)}
    inputs = np.stack(
        [np.stack([unit.left.input_ids, unit.right.input_ids]) for unit in unit_list]
    ).astype(np.int32)
    labels = np.stack(
        [np.stack([unit.left.labels, unit.right.labels]) for unit in unit_list]
    ).astype(np.int32)
    answer_positions = np.asarray(
        [[unit.left.answer_position, unit.right.answer_position] for unit in unit_list],
        dtype=np.int16,
    )
    verifier_targets = np.asarray(
        [[unit.left.verifier_target, unit.right.verifier_target] for unit in unit_list],
        dtype=np.int16,
    )
    tension_targets = np.asarray(
        [[unit.left.tension_target, unit.right.tension_target] for unit in unit_list],
        dtype=np.float32,
    )
    orbit_pairs = np.full((len(unit_list), 4), -1, dtype=np.int16)
    decomposition_pairs = np.full((len(unit_list), 4), -1, dtype=np.int16)
    for index, unit in enumerate(unit_list):
        pair = np.asarray(
            [0, unit.left.answer_position, 1, unit.right.answer_position],
            dtype=np.int16,
        )
        if unit.relationship == "orbit":
            orbit_pairs[index] = pair
        elif unit.relationship == "decomposition":
            decomposition_pairs[index] = pair
    arrays = {
        "input_ids": inputs,
        "labels": labels,
        "answer_positions": answer_positions,
        "verifier_targets": verifier_targets,
        "tension_targets": tension_targets,
        "orbit_pairs": orbit_pairs,
        "decomposition_pairs": decomposition_pairs,
        "domain_ids": np.asarray(
            [DOMAIN_ORDER.index(unit.domain) for unit in unit_list], dtype=np.int8
        ),
        "record_indices": np.asarray(
            [
                [record_index[unit.left.record_id], record_index[unit.right.record_id]]
                for unit in unit_list
            ],
            dtype=np.int32,
        ),
    }
    table = [
        {"record_index": index, "record_id": record_id}
        for index, record_id in enumerate(record_ids)
    ]
    return arrays, table


def write_deterministic_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(
            temporary,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(
                    buffer, np.asarray(arrays[name]), allow_pickle=False
                )
                info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_units(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {name: payload[name] for name in payload.files}


def validate_unit_arrays(
    arrays: Mapping[str, np.ndarray], config: Mapping[str, Any]
) -> dict[str, Any]:
    required = {
        "input_ids",
        "labels",
        "answer_positions",
        "verifier_targets",
        "tension_targets",
        "orbit_pairs",
        "decomposition_pairs",
        "domain_ids",
        "record_indices",
    }
    if set(arrays) != required:
        raise ValueError("Tokenized unit array names differ")
    inputs = arrays["input_ids"]
    labels = arrays["labels"]
    sequence_length = int(config["tokenized_units"]["sequence_length"])
    rows_per_unit = int(config["tokenized_units"]["rows_per_unit"])
    if inputs.shape != labels.shape or inputs.shape[1:] != (
        rows_per_unit,
        sequence_length,
    ):
        raise ValueError("Tokenized unit shape differs from frozen work")
    if np.any(inputs < 0) or np.any(labels < 0):
        raise ValueError("Full-work units must not contain masked/pad token IDs")
    counts = {
        domain: int(np.sum(arrays["domain_ids"] == index))
        for index, domain in enumerate(DOMAIN_ORDER)
    }
    if any(count == 0 for count in counts.values()):
        raise ValueError("Every persistent domain needs train units")
    verifier = arrays["verifier_targets"]
    eligible_verifier = verifier[verifier != -100]
    if set(map(int, np.unique(eligible_verifier))) != {0, 1, 2}:
        raise ValueError("Verifier unit targets are not three-class")
    tension = arrays["tension_targets"]
    eligible_tension = tension[~np.isnan(tension)]
    if set(map(float, np.unique(eligible_tension))) != {0.0, 1.0}:
        raise ValueError("Tension unit targets are constant")
    return {
        "units": int(inputs.shape[0]),
        "shape": list(inputs.shape),
        "tokens_per_unit": int(rows_per_unit * sequence_length),
        "domain_unit_counts": counts,
        "verifier_target_counts": {
            str(value): int(np.sum(eligible_verifier == value)) for value in (0, 1, 2)
        },
        "tension_target_counts": {
            str(value): int(np.sum(eligible_tension == value)) for value in (0.0, 1.0)
        },
        "no_padding_or_masked_lm_tokens": True,
    }


def write_record_table(path: str | Path, table: list[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"".join(canonical_json_bytes(row) for row in table))
