"""Deterministic licensed-corpus records, fresh semantic worlds, and verifiers."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import html
import itertools
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping
import unicodedata
import xml.etree.ElementTree as ET

from .config import canonical_json_bytes


SCHEMA_VERSION = "tslm.corpus_record.v1"
GENERATED_LICENCE = "CC0-1.0"
GENERATED_REVISION = "genesis_corpus_v1_generators"
RESPONSE_CONTRACT = "genesis_bare_json_v1"
ORBIT_FAMILIES = (
    "boolean_dag",
    "deterministic_fsm",
    "typed_stack_machine",
    "modular_chain",
    "labelled_graph",
    "finite_constraint",
)
TRANSFORMATIONS = (
    "canonical",
    "lexical_contrast",
    "structural_contrast",
    "adjudicator",
)
PALETTES = {
    "identity": ("A", "B", "C", "D", "E", "F", "G", "H"),
    "palette_a": ("K", "L", "M", "N", "O", "P", "Q", "R"),
    "palette_b": ("u7", "w2", "x9", "y4", "z1", "t8", "s3", "r6"),
    "generated_palette_holdout_v1": (
        "g17",
        "g29",
        "g31",
        "g43",
        "g47",
        "g59",
        "g61",
        "g73",
    ),
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_identifier(prefix: str, value: Any) -> str:
    digest = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    return f"{prefix}-{digest[:24]}"


def split_for_group(group: str, config: Mapping[str, Any], family: str) -> str:
    split = config["split"]
    if family == split["held_out_family_forced_test"]:
        return "test"
    bucket = int(hashlib.sha256(group.encode("utf-8")).hexdigest(), 16) % int(
        split["modulus"]
    )
    if bucket in split["test_residues"]:
        return "test"
    if bucket in split["validation_residues"]:
        return "validation"
    if bucket in split["train_residues"]:
        return "train"
    raise ValueError(f"Split bucket {bucket} is not assigned")


def strict_response(answer: str, support: str) -> str:
    if support not in {"accept", "reject"}:
        raise ValueError(f"Unsupported decision: {support}")
    return json.dumps(
        {"answer": str(answer), "support": support},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def parse_strict_response(response: str) -> dict[str, str] | None:
    try:
        value = json.loads(response)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(value, dict)
        or set(value) != {"answer", "support"}
        or not isinstance(value["answer"], str)
        or value["support"] not in {"accept", "reject"}
        or strict_response(value["answer"], value["support"]) != response
    ):
        return None
    return {"answer": value["answer"], "support": value["support"]}


def format_record_text(prompt: str, response: str) -> str:
    prompt = unicodedata.normalize("NFC", " ".join(prompt.split()))
    response = unicodedata.normalize("NFC", response)
    return f"[BOS] {prompt} [SEP] {response} [EOS]"


def _verifier(
    *,
    result: str,
    schema_valid: bool | None,
    expected: str | None,
    candidate: str | None,
    identity: str | None,
) -> dict[str, Any]:
    return {
        "identity": identity,
        "version": "1" if identity else None,
        "result": result,
        "schema_valid": schema_valid,
        "expected_answer": expected,
        "candidate_answer": candidate,
    }


def make_record(
    *,
    record_id: str,
    text: str,
    source: str,
    source_revision: str,
    licence: str,
    natural_generated: str,
    semantic_family: str,
    split: str,
    leakage_group: str,
    semantic_task_id: str | None,
    orbit_id: str | None,
    transformation_type: str | None,
    symbol_palette: str | None,
    verifier: Mapping[str, Any],
    intervention_type: str,
    verifier_class: int | None,
    tension: float | None,
    relation: str,
    response_schema: str,
    answer_polarity: str | None,
    orbit_partner_ids: Iterable[str] = (),
    decomposition_partner_ids: Iterable[str] = (),
) -> dict[str, Any]:
    normalized = unicodedata.normalize("NFC", text)
    record = {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id,
        "text": normalized,
        "source": source,
        "source_revision": source_revision,
        "licence": licence,
        "content_hash": sha256_text(normalized),
        "natural_generated": natural_generated,
        "semantic_family": semantic_family,
        "split": split,
        "leakage_group": leakage_group,
        "semantic_task_id": semantic_task_id,
        "orbit_id": orbit_id,
        "transformation_type": transformation_type,
        "symbol_palette": symbol_palette,
        "verifier": dict(verifier),
        "intervention_type": intervention_type,
        "target_labels": {
            "verifier_class": verifier_class,
            "tension": tension,
            "relation": relation,
            "response_schema": response_schema,
            "answer_polarity": answer_polarity,
        },
        "pair_links": {
            "orbit_partner_ids": sorted(orbit_partner_ids),
            "decomposition_partner_ids": sorted(decomposition_partner_ids),
        },
    }
    validate_record(record)
    return record


RECORD_KEYS = {
    "schema_version",
    "record_id",
    "text",
    "source",
    "source_revision",
    "licence",
    "content_hash",
    "natural_generated",
    "semantic_family",
    "split",
    "leakage_group",
    "semantic_task_id",
    "orbit_id",
    "transformation_type",
    "symbol_palette",
    "verifier",
    "intervention_type",
    "target_labels",
    "pair_links",
}


def validate_record(record: Mapping[str, Any]) -> None:
    if set(record) != RECORD_KEYS:
        raise ValueError(
            f"Record keys differ: missing={sorted(RECORD_KEYS - set(record))}, "
            f"extra={sorted(set(record) - RECORD_KEYS)}"
        )
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unexpected corpus record schema")
    for key in (
        "record_id",
        "text",
        "source",
        "source_revision",
        "licence",
        "semantic_family",
        "leakage_group",
    ):
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"Record {key} must be a non-empty string")
    record["text"].encode("utf-8", errors="strict")
    if unicodedata.normalize("NFC", record["text"]) != record["text"]:
        raise ValueError("Record text is not NFC-normalized")
    if record["content_hash"] != sha256_text(record["text"]):
        raise ValueError(f"Content hash mismatch for {record['record_id']}")
    if record["natural_generated"] not in {"natural", "generated"}:
        raise ValueError("Invalid natural/generated status")
    if record["split"] not in {"train", "validation", "test"}:
        raise ValueError("Invalid split")
    if record["intervention_type"] not in {
        "none",
        "direct",
        "cheap_decomposition",
        "repair",
        "regression",
        "schema_control",
    }:
        raise ValueError("Invalid intervention type")
    verifier = record["verifier"]
    if set(verifier) != {
        "identity",
        "version",
        "result",
        "schema_valid",
        "expected_answer",
        "candidate_answer",
    }:
        raise ValueError("Invalid verifier object")
    if verifier["result"] not in {
        "correct",
        "incorrect",
        "schema_invalid",
        "not_applicable",
    }:
        raise ValueError("Invalid verifier result")
    labels = record["target_labels"]
    if set(labels) != {
        "verifier_class",
        "tension",
        "relation",
        "response_schema",
        "answer_polarity",
    }:
        raise ValueError("Invalid target-label object")
    if labels["verifier_class"] not in {None, 0, 1, 2}:
        raise ValueError("Invalid verifier class")
    if labels["tension"] is not None and not 0.0 <= labels["tension"] <= 1.0:
        raise ValueError("Invalid tension target")
    if labels["relation"] not in {
        "not_applicable",
        "stable",
        "repair",
        "regression",
    }:
        raise ValueError("Invalid relation")
    if labels["response_schema"] not in {
        "natural_text",
        "bare_json",
        "invalid_candidate",
    }:
        raise ValueError("Invalid response schema")
    links = record["pair_links"]
    if set(links) != {"orbit_partner_ids", "decomposition_partner_ids"}:
        raise ValueError("Invalid pair links")
    if not all(isinstance(item, str) and item for values in links.values() for item in values):
        raise ValueError("Invalid partner ID")


def canonical_jsonl(records: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical_json_bytes(dict(record)) for record in records)


def _paragraph_chunks(paragraphs: Iterable[str], maximum: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        words = paragraph.split()
        pieces: list[str] = []
        piece = ""
        for word in words:
            candidate = word if not piece else f"{piece} {word}"
            if len(candidate) > maximum and piece:
                pieces.append(piece)
                piece = word
            else:
                piece = candidate
        if piece:
            pieces.append(piece)
        for item in pieces:
            candidate = item if not current else f"{current}\n\n{item}"
            if len(candidate) > maximum and current:
                chunks.append(current)
                current = item
            else:
                current = candidate
    if current:
        chunks.append(current)
    return chunks


def extract_natural_records(
    *,
    source: Mapping[str, Any],
    checkout: Path,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    processing = config["natural_processing"]
    records: list[dict[str, Any]] = []
    for path in sorted(checkout.glob(processing["include_glob"])):
        name = path.stem.lower()
        if any(fragment in name for fragment in processing["exclude_name_fragments"]):
            continue
        raw = path.read_bytes()
        raw.decode("utf-8", errors="strict")
        root = ET.fromstring(raw)
        paragraphs: list[str] = []
        for element in root.iter():
            if element.tag.rsplit("}", 1)[-1] != "p":
                continue
            text = html.unescape(" ".join("".join(element.itertext()).split()))
            text = unicodedata.normalize("NFC", text)
            if len(text) >= int(processing["minimum_paragraph_characters"]):
                paragraphs.append(text)
        group = f"natural:{source['source_id']}:{path.stem}"
        split = split_for_group(group, config, "general_english")
        for index, text in enumerate(
            _paragraph_chunks(paragraphs, int(processing["maximum_chunk_characters"]))
        ):
            if len(text) < int(processing["minimum_paragraph_characters"]):
                continue
            record_id = f"{source['source_id']}:{path.stem}:{index:04d}"
            records.append(
                make_record(
                    record_id=record_id,
                    text=text,
                    source=source["source_id"],
                    source_revision=source["revision"],
                    licence=source["licence"],
                    natural_generated="natural",
                    semantic_family="general_english",
                    split=split,
                    leakage_group=group,
                    semantic_task_id=None,
                    orbit_id=None,
                    transformation_type=None,
                    symbol_palette=None,
                    verifier=_verifier(
                        result="not_applicable",
                        schema_valid=None,
                        expected=None,
                        candidate=None,
                        identity=None,
                    ),
                    intervention_type="none",
                    verifier_class=None,
                    tension=None,
                    relation="not_applicable",
                    response_schema="natural_text",
                    answer_polarity=None,
                )
            )
    return records


def word_shingles(text: str, size: int) -> frozenset[tuple[str, ...]]:
    words = re.findall(r"[\w']+", text.casefold())
    if len(words) < size:
        return frozenset({tuple(words)}) if words else frozenset()
    return frozenset(tuple(words[index : index + size]) for index in range(len(words) - size + 1))


def deduplicate_natural(
    records: Iterable[dict[str, Any]], *, shingle_size: int, threshold: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    retained: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    exact: dict[str, str] = {}
    shingle_cache: list[frozenset[tuple[str, ...]]] = []
    inverted: dict[tuple[str, ...], set[int]] = {}
    for record in sorted(records, key=lambda item: item["record_id"]):
        duplicate = exact.get(record["content_hash"])
        if duplicate is not None:
            exclusions.append(
                {
                    "schema_version": "tslm.corpus_exclusion.v1",
                    "record_id": record["record_id"],
                    "raw_sha256": record["content_hash"],
                    "reason": "exact_natural_duplicate",
                    "retained_record_id": duplicate,
                }
            )
            continue
        shingles = word_shingles(record["text"], shingle_size)
        candidates: set[int] = set()
        for shingle in shingles:
            candidates.update(inverted.get(shingle, set()))
        near: tuple[str, float] | None = None
        for index in sorted(candidates):
            other = shingle_cache[index]
            union = len(shingles | other)
            score = len(shingles & other) / union if union else 1.0
            if score >= threshold:
                near = (retained[index]["record_id"], score)
                break
        if near is not None:
            exclusions.append(
                {
                    "schema_version": "tslm.corpus_exclusion.v1",
                    "record_id": record["record_id"],
                    "raw_sha256": record["content_hash"],
                    "reason": "near_natural_duplicate",
                    "retained_record_id": near[0],
                    "word_shingle_jaccard": near[1],
                }
            )
            continue
        index = len(retained)
        retained.append(record)
        shingle_cache.append(shingles)
        exact[record["content_hash"]] = record["record_id"]
        for shingle in shingles:
            inverted.setdefault(shingle, set()).add(index)
    return retained, exclusions


def generated_code_tasks(
    config: Mapping[str, Any], generated_revision: str = GENERATED_REVISION
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    count = int(config["generated_counts"]["code_semantic_tasks"])
    for index in range(count):
        modulus = 11 + (index * 17) % 113
        multiplier = 2 + (index * 7) % 19
        offset = (index * 13 + 5) % modulus
        values = [(index * (position + 3) + position * position + 7) % 97 for position in range(6)]
        expected = offset
        for position, value in enumerate(values):
            expected = (expected * multiplier + value + position) % modulus
        function = f"fold_verified_{index:04d}"
        source_code = (
            f"def {function}(values, offset={offset}):\n"
            "    accumulator = offset\n"
            "    for position, value in enumerate(values):\n"
            f"        accumulator = (accumulator * {multiplier} + value + position) % {modulus}\n"
            "    return accumulator\n\n"
            f"assert {function}({values!r}) == {expected}\n"
        )
        ast.parse(source_code)
        namespace: dict[str, Any] = {"enumerate": enumerate}
        exec(compile(source_code, f"<{function}>", "exec"), {"__builtins__": namespace}, namespace)
        semantic = {
            "kind": "verified_code",
            "index": index,
            "function": function,
            "values": values,
            "offset": offset,
            "multiplier": multiplier,
            "modulus": modulus,
            "expected": expected,
            "source_code": source_code,
        }
        task_id = stable_identifier("code", semantic)
        group = f"semantic:{task_id}"
        split = split_for_group(group, config, "code")
        text = f"[BOS] Verified deterministic Python fixture. [SEP]\n{source_code}[EOS]"
        records.append(
            make_record(
                record_id=f"{task_id}:module",
                text=text,
                source="genesis-generated-code-v1",
                source_revision=generated_revision,
                licence=GENERATED_LICENCE,
                natural_generated="generated",
                semantic_family="code",
                split=split,
                leakage_group=group,
                semantic_task_id=task_id,
                orbit_id=None,
                transformation_type="canonical",
                symbol_palette="identity",
                verifier=_verifier(
                    result="correct",
                    schema_valid=None,
                    expected=str(expected),
                    candidate=str(expected),
                    identity="genesis_python_execution_v1",
                ),
                intervention_type="direct",
                verifier_class=None,
                tension=None,
                relation="not_applicable",
                response_schema="natural_text",
                answer_polarity="integer",
            )
        )
        tasks.append(
            {
                "schema_version": "tslm.semantic_task.v1",
                "semantic_task_id": task_id,
                "semantic_family": "code",
                "split": split,
                "leakage_group": group,
                "semantic": semantic,
                "expected_answer": str(expected),
                "verifier": "genesis_python_execution_v1",
                "generator_revision": generated_revision,
            }
        )
    return records, tasks


def generated_mathematics_tasks(
    config: Mapping[str, Any], generated_revision: str = GENERATED_REVISION
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    count = int(config["generated_counts"]["mathematics_semantic_tasks"])
    for index in range(count):
        a = 2 + (index * 11) % 191
        b = 3 + (index * 17) % 193
        c = 5 + (index * 23) % 197
        modulus = 19 + (index * 29) % 181
        expected = (a * b + c) % modulus
        semantic = {"a": a, "b": b, "c": c, "modulus": modulus}
        task_id = stable_identifier("math", semantic)
        group = f"semantic:{task_id}"
        split = split_for_group(group, config, "mathematics")
        record_ids = [f"{task_id}:canonical", f"{task_id}:lexical"]
        prompts = [
            f"Compute exactly: (({a} times {b}) plus {c}) modulo {modulus}.",
            f"Starting from zero, add {c} after multiplying {a} by {b}; report the remainder on division by {modulus}.",
        ]
        for slot, prompt, record_id, partner in zip(
            ("canonical", "lexical_contrast"),
            prompts,
            record_ids,
            reversed(record_ids),
            strict=True,
        ):
            response = strict_response(str(expected), "accept")
            records.append(
                make_record(
                    record_id=record_id,
                    text=format_record_text(prompt, response),
                    source="genesis-generated-mathematics-v1",
                    source_revision=generated_revision,
                    licence=GENERATED_LICENCE,
                    natural_generated="generated",
                    semantic_family="mathematics",
                    split=split,
                    leakage_group=group,
                    semantic_task_id=task_id,
                    orbit_id=task_id,
                    transformation_type=slot,
                    symbol_palette="identity" if slot == "canonical" else "palette_a",
                    verifier=_verifier(
                        result="correct",
                        schema_valid=True,
                        expected=str(expected),
                        candidate=str(expected),
                        identity="genesis_exact_modular_v1",
                    ),
                    intervention_type="direct",
                    verifier_class=0,
                    tension=0.0,
                    relation="stable",
                    response_schema="bare_json",
                    answer_polarity="integer",
                    orbit_partner_ids=[partner],
                )
            )
        tasks.append(
            {
                "schema_version": "tslm.semantic_task.v1",
                "semantic_task_id": task_id,
                "semantic_family": "mathematics",
                "split": split,
                "leakage_group": group,
                "semantic": semantic,
                "expected_answer": str(expected),
                "verifier": "genesis_exact_modular_v1",
                "generator_revision": generated_revision,
            }
        )
    return records, tasks


def generated_tslc_tasks(
    config: Mapping[str, Any], generated_revision: str = GENERATED_REVISION
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    count = int(config["generated_counts"]["tslc_semantic_tasks"])
    entities = ("Aster", "Beryl", "Cinder", "Dapple", "Ember", "Fallow", "Glimmer", "Harbor")
    kinds = ("sensor", "vessel", "archive", "signal", "module", "garden", "bridge", "station")
    places = ("north_bay", "quiet_yard", "lower_hall", "west_pier", "green_room", "upper_shelf")
    for index in range(count):
        entity = f"{entities[index % len(entities)]}_{index:04d}"
        kind = kinds[(index * 3) % len(kinds)]
        place = places[(index * 5) % len(places)]
        semantic = {"entity": entity, "kind": kind, "place": place}
        task_id = stable_identifier("tslc", semantic)
        group = f"semantic:{task_id}"
        split = split_for_group(group, config, "tslc")
        record_ids = [f"{task_id}:canonical", f"{task_id}:lexical"]
        prompts = [
            f"FACT type({entity},{kind}). RULE type(X,{kind}) -> located_at(X,{place}). QUERY located_at({entity},?).",
            f"Every {kind} is located at {place}. {entity} is a {kind}. Return the entailed location for {entity}.",
        ]
        response = strict_response(place, "accept")
        for slot, prompt, record_id, partner in zip(
            ("canonical", "lexical_contrast"),
            prompts,
            record_ids,
            reversed(record_ids),
            strict=True,
        ):
            records.append(
                make_record(
                    record_id=record_id,
                    text=format_record_text(prompt, response),
                    source="genesis-generated-tslc-v1",
                    source_revision=generated_revision,
                    licence=GENERATED_LICENCE,
                    natural_generated="generated",
                    semantic_family="tslc",
                    split=split,
                    leakage_group=group,
                    semantic_task_id=task_id,
                    orbit_id=task_id,
                    transformation_type=slot,
                    symbol_palette="identity" if slot == "canonical" else "palette_a",
                    verifier=_verifier(
                        result="correct",
                        schema_valid=True,
                        expected=place,
                        candidate=place,
                        identity="genesis_tslc_entailment_v1",
                    ),
                    intervention_type="direct",
                    verifier_class=0,
                    tension=0.0,
                    relation="stable",
                    response_schema="bare_json",
                    answer_polarity="symbol",
                    orbit_partner_ids=[partner],
                )
            )
        tasks.append(
            {
                "schema_version": "tslm.semantic_task.v1",
                "semantic_task_id": task_id,
                "semantic_family": "tslc",
                "split": split,
                "leakage_group": group,
                "semantic": semantic,
                "expected_answer": place,
                "verifier": "genesis_tslc_entailment_v1",
                "generator_revision": generated_revision,
            }
        )
    return records, tasks


def _world_rng(seed: int, family: str, index: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{family}:{index}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def generate_world(family: str, index: int, seed: int) -> dict[str, Any]:
    rng = _world_rng(seed, family, index)
    if family == "boolean_dag":
        values = [bool(rng.getrandbits(1)) for _ in range(3)]
        nodes: list[dict[str, Any]] = [
            {"name": f"n{i}", "op": "input", "value": value}
            for i, value in enumerate(values)
        ]
        operations = ("and", "or", "xor", "not")
        for node_index in range(3, 7):
            op = rng.choice(operations)
            left = rng.randrange(node_index)
            args = [f"n{left}"]
            if op != "not":
                right = rng.randrange(node_index)
                args.append(f"n{right}")
            nodes.append({"name": f"n{node_index}", "op": op, "args": args})
        return {"family": family, "nodes": nodes, "output": "n6"}
    if family == "deterministic_fsm":
        states = [f"q{i}" for i in range(4)]
        alphabet = ["a", "b"]
        transitions = {
            state: {symbol: rng.choice(states) for symbol in alphabet} for state in states
        }
        symbols = [rng.choice(alphabet) for _ in range(7)]
        return {
            "family": family,
            "states": states,
            "alphabet": alphabet,
            "start": states[0],
            "transitions": transitions,
            "input": symbols,
        }
    if family == "typed_stack_machine":
        # A bijective index code avoids accidental duplicate semantic objects
        # while retaining a nontrivial 16 x 3^3 program space.
        code = (index * 137 + seed) % 432
        initial = [bool((code >> bit) & 1) for bit in range(4)]
        operation_code = code // 16
        operations = []
        for _ in range(3):
            operations.append(("AND", "OR", "XOR")[operation_code % 3])
            operation_code //= 3
        program = ["PUSH_TRUE" if value else "PUSH_FALSE" for value in initial]
        program.extend([operations[0], "NOT", operations[1], operations[2]])
        return {"family": family, "program": program}
    if family == "modular_chain":
        modulus = rng.randrange(7, 31)
        start = rng.randrange(modulus)
        operations = [
            {"multiply": rng.randrange(1, modulus), "add": rng.randrange(modulus)}
            for _ in range(5)
        ]
        return {
            "family": family,
            "modulus": modulus,
            "start": start,
            "operations": operations,
        }
    if family == "labelled_graph":
        states = [f"v{i}" for i in range(5)]
        labels = ["red", "blue"]
        edges = {
            state: {label: rng.choice(states) for label in labels} for state in states
        }
        path = [rng.choice(labels) for _ in range(7)]
        return {
            "family": family,
            "states": states,
            "labels": labels,
            "start": states[0],
            "edges": edges,
            "path": path,
        }
    if family == "finite_constraint":
        variables = ["x", "y", "z"]
        domain = list(range(10))
        code = (index * 137 + seed) % 1000
        target = {
            "x": code % 10,
            "y": (code // 10) % 10,
            "z": (code // 100) % 10,
        }
        constraints: list[dict[str, Any]] = [
            {"kind": "sum", "left": "x", "right": "y", "value": target["x"] + target["y"]},
            {"kind": "sum", "left": "y", "right": "z", "value": target["y"] + target["z"]},
            {"kind": "difference", "left": "x", "right": "z", "value": target["x"] - target["z"]},
            {"kind": "equal", "left": "y", "value": target["y"]},
        ]
        solutions = _constraint_solutions(variables, domain, constraints)
        if solutions != [target]:
            raise AssertionError("Finite-constraint generator failed uniqueness")
        return {
            "family": family,
            "variables": variables,
            "domain": domain,
            "constraints": constraints,
        }
    raise ValueError(f"Unknown semantic family: {family}")


def _constraint_solutions(
    variables: list[str], domain: list[int], constraints: list[dict[str, Any]]
) -> list[dict[str, int]]:
    results: list[dict[str, int]] = []
    for values in itertools.product(domain, repeat=len(variables)):
        assignment = dict(zip(variables, values, strict=True))
        valid = True
        for constraint in constraints:
            kind = constraint["kind"]
            left = assignment[constraint["left"]]
            if kind == "equal":
                valid = left == constraint["value"]
            else:
                right = assignment[constraint["right"]]
                if kind == "sum":
                    valid = left + right == constraint["value"]
                elif kind == "difference":
                    valid = left - right == constraint["value"]
                else:
                    raise ValueError(f"Unknown constraint kind: {kind}")
            if not valid:
                break
        if valid:
            results.append(assignment)
    return results


def solve_world(world: Mapping[str, Any]) -> tuple[str, list[str]]:
    family = world["family"]
    trace: list[str] = []
    if family == "boolean_dag":
        values: dict[str, bool] = {}
        for node in world["nodes"]:
            if node["op"] == "input":
                value = bool(node["value"])
            else:
                args = [values[name] for name in node["args"]]
                if node["op"] == "and":
                    value = args[0] and args[1]
                elif node["op"] == "or":
                    value = args[0] or args[1]
                elif node["op"] == "xor":
                    value = args[0] != args[1]
                elif node["op"] == "not":
                    value = not args[0]
                else:
                    raise ValueError("Unknown Boolean operation")
            values[node["name"]] = value
            trace.append(f"{node['name']}={str(value).lower()}")
        return str(values[world["output"]]).lower(), trace
    if family == "deterministic_fsm":
        state = world["start"]
        for symbol in world["input"]:
            state = world["transitions"][state][symbol]
            trace.append(state)
        return state, trace
    if family == "typed_stack_machine":
        stack: list[bool] = []
        for instruction in world["program"]:
            if instruction == "PUSH_TRUE":
                stack.append(True)
            elif instruction == "PUSH_FALSE":
                stack.append(False)
            elif instruction == "NOT":
                stack.append(not stack.pop())
            else:
                right = stack.pop()
                left = stack.pop()
                if instruction == "AND":
                    stack.append(left and right)
                elif instruction == "OR":
                    stack.append(left or right)
                elif instruction == "XOR":
                    stack.append(left != right)
                else:
                    raise ValueError("Unknown stack instruction")
            trace.append(
                "[" + ",".join(str(value).lower() for value in stack) + "]"
            )
        return str(stack[-1]).lower(), trace
    if family == "modular_chain":
        value = int(world["start"])
        modulus = int(world["modulus"])
        for operation in world["operations"]:
            value = (value * operation["multiply"] + operation["add"]) % modulus
            trace.append(str(value))
        return str(value), trace
    if family == "labelled_graph":
        state = world["start"]
        for label in world["path"]:
            state = world["edges"][state][label]
            trace.append(state)
        return state, trace
    if family == "finite_constraint":
        solutions = _constraint_solutions(
            list(world["variables"]), list(world["domain"]), list(world["constraints"])
        )
        if len(solutions) != 1:
            raise ValueError("Finite constraint world lacks one exact solution")
        answer = ",".join(f"{name}={solutions[0][name]}" for name in world["variables"])
        return answer, [answer]
    raise ValueError(f"Unknown semantic family: {family}")


def wrong_answer(world: Mapping[str, Any], expected: str) -> str:
    family = world["family"]
    if family in {"boolean_dag", "typed_stack_machine"}:
        return "false" if expected == "true" else "true"
    if family == "modular_chain":
        return str((int(expected) + 1) % int(world["modulus"]))
    if family in {"deterministic_fsm", "labelled_graph"}:
        return next(state for state in world["states"] if state != expected)
    if family == "finite_constraint":
        assignment = dict(item.split("=", 1) for item in expected.split(","))
        variable = world["variables"][0]
        assignment[variable] = str((int(assignment[variable]) + 1) % len(world["domain"]))
        return ",".join(f"{name}={assignment[name]}" for name in world["variables"])
    raise ValueError(f"Unknown family: {family}")


def _palette_map(world: Mapping[str, Any], palette: str) -> dict[str, str]:
    tokens = PALETTES[palette]
    family = world["family"]
    if family == "boolean_dag":
        names = [node["name"] for node in world["nodes"]]
    elif family in {"deterministic_fsm", "labelled_graph"}:
        names = list(world["states"])
    elif family == "finite_constraint":
        names = list(world["variables"])
    else:
        names = []
    if palette == "identity":
        return {name: name for name in names}
    return {name: tokens[index] for index, name in enumerate(names)}


def render_world(
    world: Mapping[str, Any],
    *,
    transformation: str,
    palette: str,
    decomposition: list[str] | None = None,
    proposal: str | None = None,
    intervention: str = "direct",
) -> str:
    if transformation not in TRANSFORMATIONS:
        raise ValueError("Unknown transformation")
    mapping = _palette_map(world, palette)

    def mapped(name: str) -> str:
        return mapping.get(name, name)

    family = world["family"]
    facts: list[str]
    question: str
    if family == "boolean_dag":
        facts = []
        for node in world["nodes"]:
            if node["op"] == "input":
                facts.append(f"{mapped(node['name'])} is {str(node['value']).lower()}")
            else:
                args = ",".join(mapped(name) for name in node["args"])
                facts.append(f"{mapped(node['name'])}={node['op'].upper()}({args})")
        question = f"Return the Boolean value at {mapped(world['output'])}."
    elif family == "deterministic_fsm":
        facts = [
            f"on {symbol}, {mapped(state)} -> {mapped(target)}"
            for state in world["states"]
            for symbol, target in world["transitions"][state].items()
        ]
        facts.extend(
            [
                f"start={mapped(world['start'])}",
                "input=" + ",".join(world["input"]),
            ]
        )
        question = "Return final canonical state."
    elif family == "typed_stack_machine":
        facts = ["program=" + ",".join(world["program"])]
        question = "Return final Boolean stack top."
    elif family == "modular_chain":
        facts = [f"modulus={world['modulus']}", f"start={world['start']}"]
        facts.extend(
            f"step {index + 1}: x=({operation['multiply']}*x+{operation['add']}) mod {world['modulus']}"
            for index, operation in enumerate(world["operations"])
        )
        question = "Return final integer."
    elif family == "labelled_graph":
        facts = [
            f"{mapped(state)} -{label}-> {mapped(target)}"
            for state in world["states"]
            for label, target in world["edges"][state].items()
        ]
        facts.extend(
            [
                f"start={mapped(world['start'])}",
                "path=" + ",".join(world["path"]),
            ]
        )
        question = "Return final canonical vertex."
    elif family == "finite_constraint":
        facts = ["domain=" + ",".join(map(str, world["domain"]))]
        for constraint in world["constraints"]:
            left = mapped(constraint["left"])
            if constraint["kind"] == "equal":
                facts.append(f"{left}={constraint['value']}")
            else:
                symbol = "+" if constraint["kind"] == "sum" else "-"
                facts.append(
                    f"{left}{symbol}{mapped(constraint['right'])}={constraint['value']}"
                )
        question = "Return unique canonical x,y,z assignment."
    else:
        raise ValueError(f"Unknown family: {family}")

    if any(surface != canonical for canonical, surface in mapping.items()):
        facts.insert(
            0,
            "legend "
            + ",".join(f"{mapped(name)}={name}" for name in mapping),
        )

    if transformation == "canonical":
        body = "; ".join(facts)
        prompt = f"Exact task. {body}. {question}"
    elif transformation == "lexical_contrast":
        body = " | ".join(reversed(facts))
        prompt = f"Equivalent restatement: {body}. Work deterministically. {question}"
    elif transformation == "structural_contrast":
        prompt = "Structured table: " + " | ".join(facts) + f". Query: {question}"
    else:
        prompt = f"Adjudicate. {'; '.join(facts)}. {question}"
        if proposal is not None:
            prompt += f" Untrusted proposal={proposal}; solve independently."
    if decomposition:
        prompt += " Verified trace: " + " -> ".join(decomposition) + "."
    if intervention == "repair" and proposal is not None:
        prompt += f" Repair incorrect draft={proposal}."
    elif intervention == "regression" and proposal is not None:
        prompt += f" Revision changed the answer to {proposal}; adjudicate it."
    elif intervention == "schema_control":
        prompt += " Candidate envelope was malformed; classify it."
    prompt += " Output only canonical bare JSON string fields answer,support."
    return prompt


@dataclass(frozen=True)
class OrbitVariant:
    suffix: str
    transformation: str
    palette: str
    intervention: str
    answer: str
    support: str
    verifier_class: int
    verifier_result: str
    schema_valid: bool
    relation: str
    decomposition: bool = False


def generated_orbit_tasks(
    config: Mapping[str, Any], generated_revision: str = GENERATED_REVISION
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    count = int(config["generated_counts"]["orbit_semantic_tasks_per_family"])
    seed = int(config["seed"])
    for family in config["orbit_families"]:
        for index in range(count):
            world = generate_world(family, index, seed)
            expected, trace = solve_world(world)
            task_id = stable_identifier("orbit", world)
            group = f"semantic:{task_id}"
            split = split_for_group(group, config, family)
            fragile = index % 3 == 0
            tension = 1.0 if fragile else 0.0
            wrong = wrong_answer(world, expected)
            variants = [
                OrbitVariant(
                    "canonical",
                    "canonical",
                    "identity",
                    "direct",
                    expected,
                    "accept",
                    0,
                    "correct",
                    True,
                    "stable",
                ),
                OrbitVariant(
                    "lexical",
                    "lexical_contrast",
                    "palette_a",
                    "direct",
                    expected,
                    "accept",
                    0,
                    "correct",
                    True,
                    "stable",
                ),
                OrbitVariant(
                    "decomposed",
                    "canonical",
                    "identity",
                    "cheap_decomposition",
                    expected,
                    "accept",
                    0,
                    "correct",
                    True,
                    "stable",
                    decomposition=True,
                ),
            ]
            if fragile:
                variants.extend(
                    [
                        OrbitVariant(
                            "repair_a", "canonical", "identity", "repair", expected, "accept", 0, "correct", True, "repair"
                        ),
                        OrbitVariant(
                            "regression_a", "canonical", "identity", "regression", wrong, "reject", 1, "incorrect", True, "regression"
                        ),
                        OrbitVariant(
                            "regression_b", "lexical_contrast", "palette_a", "regression", wrong, "reject", 1, "incorrect", True, "regression"
                        ),
                        OrbitVariant(
                            "schema_a", "canonical", "identity", "schema_control", "not-json", "reject", 2, "schema_invalid", False, "regression"
                        ),
                        OrbitVariant(
                            "schema_b", "lexical_contrast", "palette_a", "schema_control", "missing-answer-field", "reject", 2, "schema_invalid", False, "regression"
                        ),
                    ]
                )
            elif index % 3 == 1:
                variants.append(
                    OrbitVariant(
                        "repair_control", "canonical", "identity", "repair", expected, "accept", 0, "correct", True, "repair"
                    )
                )
            if split != "train":
                variants.extend(
                    [
                        OrbitVariant(
                            "structural", "structural_contrast", "palette_b", "direct", expected, "accept", 0, "correct", True, "stable"
                        ),
                        OrbitVariant(
                            "adjudicator", "adjudicator", "generated_palette_holdout_v1", "direct", expected, "accept", 0, "correct", True, "stable"
                        ),
                    ]
                )
            ids = {variant.suffix: f"{task_id}:{variant.suffix}" for variant in variants}
            for variant in variants:
                proposal = None
                if variant.intervention in {"repair", "regression"}:
                    proposal = wrong
                elif variant.intervention == "schema_control":
                    proposal = "not-json"
                elif variant.transformation == "adjudicator":
                    proposal = wrong
                prompt = render_world(
                    world,
                    transformation=variant.transformation,
                    palette=variant.palette,
                    decomposition=trace if variant.decomposition else None,
                    proposal=proposal,
                    intervention=variant.intervention,
                )
                response = strict_response(variant.answer, variant.support)
                orbit_partners: list[str] = []
                decomposition_partners: list[str] = []
                if variant.suffix == "canonical" and "lexical" in ids:
                    orbit_partners.append(ids["lexical"])
                elif variant.suffix == "lexical":
                    orbit_partners.append(ids["canonical"])
                if variant.suffix == "canonical" and "decomposed" in ids:
                    decomposition_partners.append(ids["decomposed"])
                elif variant.suffix == "decomposed":
                    decomposition_partners.append(ids["canonical"])
                records.append(
                    make_record(
                        record_id=ids[variant.suffix],
                        text=format_record_text(prompt, response),
                        source="genesis-orbit-v1",
                        source_revision=generated_revision,
                        licence=GENERATED_LICENCE,
                        natural_generated="generated",
                        semantic_family=family,
                        split=split,
                        leakage_group=group,
                        semantic_task_id=task_id,
                        orbit_id=task_id,
                        transformation_type=variant.transformation,
                        symbol_palette=variant.palette,
                        verifier=_verifier(
                            result=variant.verifier_result,
                            schema_valid=variant.schema_valid,
                            expected=expected,
                            candidate=variant.answer,
                            identity=f"genesis_{family}_verifier_v1",
                        ),
                        intervention_type=variant.intervention,
                        verifier_class=variant.verifier_class,
                        tension=tension,
                        relation=variant.relation,
                        response_schema=(
                            "invalid_candidate"
                            if variant.verifier_class == 2
                            else "bare_json"
                        ),
                        answer_polarity=(
                            expected
                            if family in {"boolean_dag", "typed_stack_machine"}
                            else "integer"
                            if family == "modular_chain"
                            else "symbolic"
                        ),
                        orbit_partner_ids=orbit_partners,
                        decomposition_partner_ids=decomposition_partners,
                    )
                )
            tasks.append(
                {
                    "schema_version": "tslm.semantic_task.v1",
                    "semantic_task_id": task_id,
                    "semantic_family": family,
                    "split": split,
                    "leakage_group": group,
                    "semantic": world,
                    "expected_answer": expected,
                    "trace": trace,
                    "fragile_training_orbit": fragile,
                    "verifier": f"genesis_{family}_verifier_v1",
                    "generator_revision": generated_revision,
                }
            )
    return records, tasks


def replay_semantic_task(task: Mapping[str, Any]) -> str:
    family = task["semantic_family"]
    semantic = task["semantic"]
    if family == "code":
        source = semantic["source_code"]
        ast.parse(source)
        namespace: dict[str, Any] = {"enumerate": enumerate}
        exec(compile(source, "<corpus-audit>", "exec"), {"__builtins__": namespace}, namespace)
        return str(semantic["expected"])
    if family == "mathematics":
        return str(
            (semantic["a"] * semantic["b"] + semantic["c"])
            % semantic["modulus"]
        )
    if family == "tslc":
        return str(semantic["place"])
    return solve_world(semantic)[0]


def replay_record(record: Mapping[str, Any], task: Mapping[str, Any] | None) -> None:
    validate_record(record)
    verifier = record["verifier"]
    if verifier["result"] == "not_applicable":
        if task is not None:
            raise ValueError("Natural record unexpectedly has a semantic task")
        return
    if task is None:
        raise ValueError(f"Verifier record lacks task: {record['record_id']}")
    expected = replay_semantic_task(task)
    if expected != task["expected_answer"] or expected != verifier["expected_answer"]:
        raise ValueError(f"Expected answer replay failed: {record['record_id']}")
    candidate = verifier["candidate_answer"]
    result = verifier["result"]
    if result == "correct" and candidate != expected:
        raise ValueError(f"Correct label has wrong candidate: {record['record_id']}")
    if result == "incorrect" and candidate == expected:
        raise ValueError(f"Incorrect label has correct candidate: {record['record_id']}")
    if result == "schema_invalid" and verifier["schema_valid"] is not False:
        raise ValueError(f"Schema-invalid label is inconsistent: {record['record_id']}")
    if record["target_labels"]["response_schema"] in {"bare_json", "invalid_candidate"}:
        response = record["text"].rsplit(" [SEP] ", 1)[-1].rsplit(" [EOS]", 1)[0]
        parsed = parse_strict_response(response)
        if parsed is None:
            raise ValueError(f"Target response violates frozen parser: {record['record_id']}")
        if parsed["answer"] != candidate:
            raise ValueError(f"Serialized candidate differs: {record['record_id']}")
        expected_support = "accept" if result == "correct" else "reject"
        if parsed["support"] != expected_support:
            raise ValueError(f"Support target differs: {record['record_id']}")


def validate_global_contamination(records: Iterable[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    record_list = list(records)
    record_ids: set[str] = set()
    hashes: dict[str, str] = {}
    leakage_splits: dict[str, str] = {}
    orbit_groups: dict[str, tuple[str, str]] = {}
    task_splits: dict[str, str] = {}
    for record in record_list:
        validate_record(record)
        record_id = record["record_id"]
        if record_id in record_ids:
            raise ValueError(f"Duplicate record ID: {record_id}")
        record_ids.add(record_id)
        if record["natural_generated"] == "generated":
            previous = hashes.setdefault(record["content_hash"], record_id)
            if previous != record_id:
                raise ValueError(f"Exact generated duplicate: {previous}/{record_id}")
        split = record["split"]
        group = record["leakage_group"]
        previous_split = leakage_splits.setdefault(group, split)
        if previous_split != split:
            raise ValueError(f"Leakage group crosses split: {group}")
        task_id = record["semantic_task_id"]
        if task_id is not None:
            previous_task_split = task_splits.setdefault(task_id, split)
            if previous_task_split != split:
                raise ValueError(f"Semantic task crosses split: {task_id}")
        orbit_id = record["orbit_id"]
        if orbit_id is not None:
            previous_orbit = orbit_groups.setdefault(orbit_id, (split, group))
            if previous_orbit != (split, group):
                raise ValueError(f"Orbit crosses split/leakage group: {orbit_id}")
        if split == "train":
            if record["semantic_family"] == config["split"]["held_out_family_forced_test"]:
                raise ValueError("Held-out finite-constraint family entered training")
            if record["transformation_type"] in config["transformations"]["held_out"]:
                raise ValueError("Held-out transformation entered training")
            if record["symbol_palette"] in config["transformations"]["held_out_palettes"]:
                raise ValueError("Held-out symbol palette entered training")
    for record in record_list:
        for partner in itertools.chain(
            record["pair_links"]["orbit_partner_ids"],
            record["pair_links"]["decomposition_partner_ids"],
        ):
            if partner not in record_ids:
                raise ValueError(
                    f"Record {record['record_id']} links missing partner {partner}"
                )
    return {
        "records": len(record_list),
        "record_ids_unique": True,
        "generated_content_hashes_unique": True,
        "leakage_groups": len(leakage_splits),
        "semantic_task_ids": len(task_splits),
        "orbit_groups": len(orbit_groups),
        "no_split_crossings": True,
        "heldouts_absent_from_train": True,
    }


def entropy_of_counts(counts: Mapping[str, int]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum(
        (count / total) * math.log2(count / total)
        for count in counts.values()
        if count
    )
