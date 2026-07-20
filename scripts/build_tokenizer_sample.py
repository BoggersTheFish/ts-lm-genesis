#!/usr/bin/env python3
"""Build the frozen small-domain sample and compare candidate BPE vocabularies."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from tslm.config import ModelConfig, config_identity, load_frozen_config, sha256_file
from tslm.data import DataRecord, data_file_record, read_jsonl, validate_leakage_splits, write_jsonl
from tslm.model import GenesisDecoder
from tslm.receipts import build_receipt, file_records, write_json_atomic


EXODUS_COMMIT = "8c8770dfedab4767fc3145ccf37d212ba969d0ac"


def split_for(group: str, config: Mapping[str, Any]) -> str:
    sample = config["sample"]
    digest = hashlib.sha256(f"{config['seed']}:{group}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % int(sample["eval_modulus"])
    return "eval" if bucket == int(sample["eval_residue"]) else "train"


def make_record(
    *,
    record_id: str,
    text: str,
    source: str,
    licence: str,
    semantic_family: str,
    leakage_group: str,
    config: Mapping[str, Any],
    verifier: str | None,
    orbit_group: str | None,
) -> DataRecord:
    return DataRecord(
        record_id=record_id,
        text=text,
        source=source,
        licence=licence,
        semantic_family=semantic_family,
        split=split_for(leakage_group, config),
        generated_or_natural="generated",
        verifier=verifier,
        orbit_group=orbit_group,
        leakage_group=leakage_group,
    )


def english_records(config: Mapping[str, Any]) -> list[DataRecord]:
    adjectives = (
        "careful", "quiet", "amber", "measured", "curious", "patient", "brisk", "luminous",
        "weathered", "precise", "gentle", "remote", "tidal", "verdant", "silver", "restless",
    )
    nouns = (
        "engineer", "gardener", "navigator", "librarian", "carpenter", "chemist", "teacher", "musician",
        "harbour", "orchard", "workshop", "archive", "meadow", "station", "observatory", "market",
    )
    verbs = (
        "examined", "repaired", "charted", "described", "balanced", "measured", "questioned", "carried",
        "assembled", "translated", "protected", "compared", "recorded", "discovered", "revised", "tested",
    )
    objects = (
        "copper instrument", "folded map", "old manuscript", "water sample", "clockwork model", "seed catalogue",
        "weather ledger", "wooden bridge", "radio circuit", "glass prism", "field notebook", "stone marker",
    )
    places = (
        "beside the estuary", "under the northern ridge", "inside the public hall", "beyond the railway",
        "near the winter garden", "at the edge of town", "along the canal", "above the chalk cliffs",
    )
    count = int(config["sample"]["general_english_records"])
    records: list[DataRecord] = []
    for index in range(count):
        adjective = adjectives[index % len(adjectives)]
        noun = nouns[(index * 3 + index // 7) % len(nouns)]
        verb = verbs[(index * 5 + 1) % len(verbs)]
        object_name = objects[(index * 7 + 2) % len(objects)]
        place = places[(index * 11 + 3) % len(places)]
        day = 1 + (index * 13) % 28
        # The study must support all three *actual* BPE capacities without
        # silently padding the vocabulary with unused added tokens. A bounded
        # identifier ledger supplies realistic proper-name/code-like long-tail
        # forms while remaining fully generated and auditable.
        index_terms = []
        for term_index in range(48):
            digest = hashlib.sha256(
                f"{config['seed']}:index-term:{index}:{term_index}".encode("utf-8")
            ).hexdigest()[:16]
            index_terms.append(f"index_{index:04x}_{term_index:02x}_{digest}")
        text = (
            f"[BOS] On the {day}th morning, the {adjective} {noun} {verb} a {object_name} {place}. "
            f"The notes distinguished observation from inference, named uncertainty explicitly, and recorded sample {index:04d}. "
            "A second reader checked the measurements before the group changed its plan. "
            "The appendix retained these opaque catalogue identifiers without assigning them meaning: "
            f"{' '.join(index_terms)}. "
            f"Why did the group preserve the earlier record? [SEP] Because comparison requires an unchanged reference. [EOS]"
        )
        group = f"english-{index:04d}"
        records.append(
            make_record(
                record_id=group,
                text=text,
                source="TS-LM Genesis deterministic English fixture generator v1",
                licence="CC0-1.0 (data/tokenizer_sample/LICENSE.md)",
                semantic_family="general_english",
                leakage_group=group,
                config=config,
                verifier=None,
                orbit_group=None,
            )
        )
    return records


def code_records(config: Mapping[str, Any]) -> list[DataRecord]:
    count = int(config["sample"]["code_records"])
    records: list[DataRecord] = []
    operations = ("+", "-", "*", "//", "%")
    for index in range(count):
        operation = operations[index % len(operations)]
        modulus = 3 + (index % 89)
        function = f"fold_signal_{index:04d}"
        text = (
            "[BOS] ```python\n"
            f"def {function}(values: list[int], offset: int = {index % 17}) -> int:\n"
            f"    \"\"\"Deterministic fixture {index}; empty inputs return the offset.\"\"\"\n"
            "    accumulator = offset\n"
            "    for position, value in enumerate(values):\n"
            f"        accumulator = (accumulator {operation} (value + position + 1)) % {modulus}\n"
            "    return accumulator\n\n"
            f"assert isinstance({function}([{index % 11}, {(index + 3) % 13}], {index % 5}), int)\n"
            "``` [EOS]"
        )
        ast.parse(text.split("```python\n", 1)[1].rsplit("\n```", 1)[0])
        group = f"code-python-{index:04d}"
        records.append(
            make_record(
                record_id=group,
                text=text,
                source="TS-LM Genesis deterministic Python fixture generator v1",
                licence="CC0-1.0 (data/tokenizer_sample/LICENSE.md)",
                semantic_family="code",
                leakage_group=group,
                config=config,
                verifier="python_ast.parse",
                orbit_group=None,
            )
        )
    return records


def mathematics_records(config: Mapping[str, Any]) -> list[DataRecord]:
    count = int(config["sample"]["mathematics_records"])
    if count % 2:
        raise ValueError("Mathematics record count must be even for paired forms")
    records: list[DataRecord] = []
    for task_index in range(count // 2):
        a = 2 + (task_index * 7) % 97
        b = 3 + (task_index * 11) % 101
        c = 5 + (task_index * 13) % 103
        modulus = 17 + (task_index * 5) % 109
        answer = (a * b + c) % modulus
        group = f"math-modular-{task_index:04d}"
        forms = (
            f"[BOS] Compute exactly: (({a} × {b}) + {c}) mod {modulus}. [SEP] {answer} [EOS]",
            f"[BOS] Let x be the remainder after multiplying {a} by {b}, adding {c}, and dividing by {modulus}. What is x? [SEP] x = {answer}. [EOS]",
        )
        for form_index, text in enumerate(forms):
            records.append(
                make_record(
                    record_id=f"{group}-form{form_index}",
                    text=text,
                    source="TS-LM Genesis verified modular-arithmetic generator v1",
                    licence="CC0-1.0 (data/tokenizer_sample/LICENSE.md)",
                    semantic_family="mathematics",
                    leakage_group=group,
                    config=config,
                    verifier="python_integer_arithmetic_v1",
                    orbit_group=group,
                )
            )
    return records


def tslc_records(config: Mapping[str, Any]) -> list[DataRecord]:
    count = int(config["sample"]["tslc_records"])
    if count % 2:
        raise ValueError("TSLC record count must be even for paired forms")
    names = ("Aster", "Beryl", "Cinder", "Dapple", "Ember", "Fallow", "Glimmer", "Harbor")
    classes = ("sensor", "vessel", "archive", "signal", "module", "garden", "bridge", "station")
    locations = ("north bay", "quiet yard", "lower hall", "west pier", "green room", "upper shelf")
    records: list[DataRecord] = []
    for world in range(count // 2):
        entity = names[world % len(names)] + str(world // len(names) or "")
        class_name = classes[(world * 3) % len(classes)]
        location = locations[(world * 5) % len(locations)]
        group = f"tslc-world-{world:04d}"
        forms = (
            f"[BOS] {entity} is a {class_name}. Every {class_name} is located in the {location}. Where is {entity}? [SEP] {entity} is in the {location}. [EOS]",
            f"[BOS] TYPE {entity} : {class_name}\nRULE {class_name} -> located_at({location})\nQUERY located_at({entity}, ?) [SEP] {location} [EOS]",
        )
        for form_index, text in enumerate(forms):
            records.append(
                make_record(
                    record_id=f"{group}-form{form_index}",
                    text=text,
                    source=(
                        "Genesis fixture derived from the bounded TSLC interface at "
                        "BoggersTheFish/ts-chat-language@a67c78885a29f11aafe4a219ca3797f1fa00803f"
                    ),
                    licence="CC0-1.0 (new fixture text; interface provenance recorded)",
                    semantic_family="tslc",
                    leakage_group=group,
                    config=config,
                    verifier="tslc_fixture_exact_entailment_v1",
                    orbit_group=group,
                )
            )
    return records


def git_output(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def exodus_records(
    config: Mapping[str, Any], repository: Path
) -> tuple[list[DataRecord], dict[str, Any]]:
    commit = git_output(repository, "rev-parse", "HEAD")
    tag_commit = git_output(repository, "rev-parse", f"{config['exodus']['tag']}^{{commit}}")
    if commit != EXODUS_COMMIT or tag_commit != EXODUS_COMMIT:
        raise RuntimeError("EXODUS adapter source is not the frozen tag/commit")
    status = git_output(repository, "status", "--porcelain=v1", "--untracked-files=all")
    if status:
        raise RuntimeError("EXODUS adapter source must be a clean snapshot")
    task_path = repository / str(config["exodus"]["task_file"])
    if sha256_file(task_path) != config["exodus"]["task_file_sha256"]:
        raise RuntimeError("Pinned EXODUS task file hash differs")

    sys.path.insert(0, str(repository / "src"))
    try:
        from exodus.orbit.rendering import (  # type: ignore[import-not-found]
            SYSTEM_MESSAGE,
            encode_semantic_answer,
            render_task,
        )
        from exodus.orbit.transformations import build_surface_plan  # type: ignore[import-not-found]
        from exodus.orbit.types import FAMILIES, SemanticTask  # type: ignore[import-not-found]

        raw_tasks = [json.loads(line) for line in task_path.read_text(encoding="utf-8").splitlines()]
        by_family: dict[str, list[Any]] = defaultdict(list)
        for raw in raw_tasks:
            by_family[raw["family"]].append(SemanticTask.from_dict(raw))
        count = int(config["sample"]["exodus_tasks_per_family"])
        records: list[DataRecord] = []
        for family in FAMILIES:
            family_tasks = by_family[family]
            # Choose a fixed train/eval composition per family so the compact
            # descriptive evaluation cannot accidentally omit a family.
            eval_count = max(1, round(count / int(config["sample"]["eval_modulus"])))
            pools = {
                split: [
                    task
                    for task in family_tasks
                    if split_for(task.task_id, config) == split
                ]
                for split in ("train", "eval")
            }

            def spread(pool: list[Any], wanted: int) -> list[Any]:
                if len(pool) < wanted:
                    raise RuntimeError(f"Not enough {family} tasks for the frozen split")
                if wanted == 1:
                    return [pool[len(pool) // 2]]
                return [
                    pool[round(index * (len(pool) - 1) / (wanted - 1))]
                    for index in range(wanted)
                ]

            selected = [
                *spread(pools["train"], count - eval_count),
                *spread(pools["eval"], eval_count),
            ]
            for task in selected:
                for slot in config["sample"]["exodus_orbit_slots"]:
                    plan = build_surface_plan(task, slot, intervention="full")
                    prompt = render_task(task, plan)
                    surface_answer = encode_semantic_answer(task, plan, task.expected_answer)
                    answer = json.dumps({"answer": surface_answer}, sort_keys=True)
                    text = f"[BOS] {SYSTEM_MESSAGE}\n\n{prompt} [SEP] {answer} [EOS]"
                    records.append(
                        make_record(
                            record_id=f"{task.task_id}-{slot}",
                            text=text,
                            source=(
                                "BoggersTheFish/ts-exodus@"
                                f"{EXODUS_COMMIT}:{config['exodus']['task_file']} plus pinned renderer"
                            ),
                            licence="NOASSERTION (no licence file found at pinned EXODUS commit)",
                            semantic_family=f"exodus/{family}",
                            leakage_group=task.task_id,
                            config=config,
                            verifier="exodus.orbit.tasks.evaluate_task",
                            orbit_group=task.task_id,
                        )
                    )
    finally:
        if sys.path[0] == str(repository / "src"):
            sys.path.pop(0)
    provenance = {
        "repository": str(config["exodus"]["repository"]),
        "commit": commit,
        "tag": str(config["exodus"]["tag"]),
        "task_file": str(config["exodus"]["task_file"]),
        "task_file_sha256": sha256_file(task_path),
        "clean_read_only_snapshot": not status,
    }
    return records, provenance


def build_sample(config: Mapping[str, Any], exodus_root: Path) -> tuple[list[DataRecord], dict[str, Any]]:
    exodus, provenance = exodus_records(config, exodus_root)
    records = [
        *english_records(config),
        *code_records(config),
        *mathematics_records(config),
        *tslc_records(config),
        *exodus,
    ]
    if len({record.record_id for record in records}) != len(records):
        raise RuntimeError("Sample record IDs are not unique")
    validate_leakage_splits(records)
    return records, provenance


def train_tokenizer(
    *, config: Mapping[str, Any], vocab_size: int, texts: Iterable[str], output: Path
) -> tuple[Tokenizer, float]:
    tokenizer = Tokenizer(models.BPE(unk_token=str(config["tokenizer"]["unk_token"])))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=int(config["tokenizer"]["min_frequency"]),
        special_tokens=[str(item) for item in config["special_tokens"]],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    started = time.perf_counter()
    tokenizer.train_from_iterator(texts, trainer=trainer)
    training_seconds = time.perf_counter() - started
    if tokenizer.get_vocab_size(with_added_tokens=True) != vocab_size:
        raise RuntimeError(
            f"Tokenizer stopped at {tokenizer.get_vocab_size()} rather than {vocab_size}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output), pretty=True)
    return tokenizer, training_seconds


def fragmentation(tokenizer: Tokenizer, records: list[DataRecord]) -> dict[str, Any]:
    aggregates: dict[str, dict[str, int]] = defaultdict(
        lambda: {"records": 0, "characters": 0, "utf8_bytes": 0, "tokens": 0, "single_character_tokens": 0, "unk_tokens": 0}
    )
    unk_id = tokenizer.token_to_id("[UNK]")
    for record in records:
        encoding = tokenizer.encode(record.text)
        bucket = aggregates[record.semantic_family]
        bucket["records"] += 1
        bucket["characters"] += len(record.text)
        bucket["utf8_bytes"] += len(record.text.encode("utf-8"))
        bucket["tokens"] += len(encoding.ids)
        bucket["single_character_tokens"] += sum(
            max(0, end - start) <= 1 for start, end in encoding.offsets
        )
        bucket["unk_tokens"] += sum(token == unk_id for token in encoding.ids)
    result: dict[str, Any] = {}
    for domain, values in sorted(aggregates.items()):
        tokens = values["tokens"]
        characters = values["characters"]
        result[domain] = {
            **values,
            "tokens_per_character": tokens / characters,
            "characters_per_token": characters / tokens,
            "tokens_per_utf8_byte": tokens / values["utf8_bytes"],
            "single_character_token_fraction": values["single_character_tokens"] / tokens,
        }
    totals = {key: sum(bucket[key] for bucket in aggregates.values()) for key in next(iter(aggregates.values()))}
    result["__all__"] = {
        **totals,
        "tokens_per_character": totals["tokens"] / totals["characters"],
        "characters_per_token": totals["characters"] / totals["tokens"],
        "tokens_per_utf8_byte": totals["tokens"] / totals["utf8_bytes"],
        "single_character_token_fraction": totals["single_character_tokens"] / totals["tokens"],
    }
    return result


def throughput_probe(
    tokenizer: Tokenizer, records: list[DataRecord], config: Mapping[str, Any], vocab_size: int
) -> dict[str, Any]:
    probe = config["throughput_probe"]
    torch.set_num_threads(int(probe["torch_threads"]))
    try:
        torch.set_num_interop_threads(int(probe["torch_interop_threads"]))
    except RuntimeError:
        # The first vocabulary fixes the process-wide setting.
        pass
    torch.use_deterministic_algorithms(True)
    token_stream: list[int] = []
    eos = tokenizer.token_to_id("[EOS]")
    for record in records:
        token_stream.extend(tokenizer.encode(record.text).ids)
        if eos is not None:
            token_stream.append(eos)
    required = int(probe["batch_size"]) * (int(probe["sequence_length"]) + 1)
    while len(token_stream) < required:
        token_stream.extend(token_stream)
    batch = torch.tensor(token_stream[:required], dtype=torch.long).view(
        int(probe["batch_size"]), int(probe["sequence_length"]) + 1
    )
    architecture = ModelConfig(
        vocab_size=vocab_size,
        context_length=int(probe["sequence_length"]),
        d_model=int(probe["d_model"]),
        n_layers=int(probe["n_layers"]),
        n_heads=int(probe["n_heads"]),
        d_ff=int(probe["d_ff"]),
    )
    torch.manual_seed(int(config["seed"]) + vocab_size)
    model = GenesisDecoder(architecture).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(probe["learning_rate"]))

    def step() -> float:
        inputs = batch[:, :-1].clone()
        labels = batch[:, 1:].clone()
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs).logits
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), labels.reshape(-1))
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    for _ in range(int(probe["warmup_steps"])):
        step()
    latencies: list[float] = []
    losses: list[float] = []
    for _ in range(int(probe["steady_state_repetitions"])):
        started = time.perf_counter()
        losses.append(step())
        latencies.append(time.perf_counter() - started)
    median = statistics.median(latencies)
    tokens_per_step = int(probe["batch_size"]) * int(probe["sequence_length"])
    return {
        "model_parameters": model.parameter_counts(),
        "latencies_seconds": latencies,
        "losses": losses,
        "latency_median_seconds": median,
        "tokens_per_second_median": tokens_per_step / median,
        "tokens_per_step": tokens_per_step,
    }


def source_manifest(
    *, sample_path: Path, config: Mapping[str, Any], exodus: Mapping[str, Any]
) -> dict[str, Any]:
    sources = [
        {
            "source": "TS-LM Genesis deterministic English fixture generator v1",
            "licence": "CC0-1.0 (data/tokenizer_sample/LICENSE.md)",
            "hash": "per-record SHA-256 in JSONL",
            "semantic_family": "general_english",
            "train_eval_split": "SHA-256 leakage-group partition from frozen config",
            "generated_or_natural": "generated",
            "verifier": None,
            "orbit_group": None,
            "leakage_group": "record ID",
        },
        {
            "source": "TS-LM Genesis deterministic Python fixture generator v1",
            "licence": "CC0-1.0 (data/tokenizer_sample/LICENSE.md)",
            "hash": "per-record SHA-256 in JSONL",
            "semantic_family": "code",
            "train_eval_split": "SHA-256 leakage-group partition from frozen config",
            "generated_or_natural": "generated",
            "verifier": "python_ast.parse",
            "orbit_group": None,
            "leakage_group": "record ID",
        },
        {
            "source": "TS-LM Genesis verified modular-arithmetic generator v1",
            "licence": "CC0-1.0 (data/tokenizer_sample/LICENSE.md)",
            "hash": "per-record SHA-256 in JSONL",
            "semantic_family": "mathematics",
            "train_eval_split": "paired forms grouped before split",
            "generated_or_natural": "generated",
            "verifier": "python_integer_arithmetic_v1",
            "orbit_group": "math semantic task ID",
            "leakage_group": "math semantic task ID",
        },
        {
            "source": "Genesis TSLC-interface fixture generator v1",
            "licence": "CC0-1.0 (new fixture text; interface provenance recorded)",
            "hash": "per-record SHA-256 in JSONL",
            "semantic_family": "tslc",
            "train_eval_split": "paired forms grouped before split",
            "generated_or_natural": "generated",
            "verifier": "tslc_fixture_exact_entailment_v1",
            "orbit_group": "fixture world ID",
            "leakage_group": "fixture world ID",
        },
        {
            "source": f"{exodus['repository']}@{exodus['commit']}:{exodus['task_file']}",
            "licence": "NOASSERTION (no licence file found at pinned EXODUS commit)",
            "hash": str(exodus["task_file_sha256"]),
            "semantic_family": "exodus/*",
            "train_eval_split": "all surface forms grouped by semantic_task_id",
            "generated_or_natural": "generated",
            "verifier": "exodus.orbit.tasks.evaluate_task",
            "orbit_group": "semantic_task_id",
            "leakage_group": "semantic_task_id",
        },
    ]
    file_entry = data_file_record(sample_path)
    payload = {
        "schema_version": "tslm.data_manifest.v1",
        "files": [file_entry],
        "sources": sources,
    }
    payload["manifest_id"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tokenizer_study_v1.json"))
    parser.add_argument("--exodus-root", type=Path, required=True)
    parser.add_argument(
        "--sample-output",
        type=Path,
        default=Path("data/tokenizer_sample/tokenizer_sample_v1.jsonl"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("data/manifests/tokenizer_sample_v1.json"),
    )
    parser.add_argument(
        "--artifacts-dir", type=Path, default=Path("artifacts/tokenizer_study")
    )
    arguments = parser.parse_args()
    config = load_frozen_config(arguments.config)
    records, exodus = build_sample(config, arguments.exodus_root.resolve())
    write_jsonl(arguments.sample_output, records)
    # Read the bytes back through the strict validator before training.
    verified_records = list(read_jsonl(arguments.sample_output))
    validate_leakage_splits(verified_records)
    manifest = source_manifest(sample_path=arguments.sample_output, config=config, exodus=exodus)
    write_json_atomic(arguments.manifest_output, manifest)

    train_records = [record for record in verified_records if record.split == "train"]
    eval_records = [record for record in verified_records if record.split == "eval"]
    candidates: list[dict[str, Any]] = []
    tokenizer_paths: list[Path] = []
    for vocab_size in config["candidate_vocab_sizes"]:
        path = arguments.artifacts_dir / "tokenizers" / f"bpe_{vocab_size}.json"
        tokenizer, training_seconds = train_tokenizer(
            config=config,
            vocab_size=int(vocab_size),
            texts=(record.text for record in train_records),
            output=path,
        )
        tokenizer_paths.append(path)
        candidates.append(
            {
                "vocab_size": int(vocab_size),
                "observed_vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
                "tokenizer_path": str(path),
                "tokenizer_sha256": sha256_file(path),
                "tokenizer_bytes": path.stat().st_size,
                "training_seconds": training_seconds,
                "eval_fragmentation": fragmentation(tokenizer, eval_records),
                "throughput_probe": throughput_probe(
                    tokenizer, train_records, config, int(vocab_size)
                ),
                "lm_head_cost": [
                    {
                        "d_model": int(width),
                        "embedding_or_tied_head_parameters": int(vocab_size) * int(width),
                        "embedding_or_tied_head_fp32_bytes": int(vocab_size) * int(width) * 4,
                        "untied_lm_head_additional_parameters": int(vocab_size) * int(width),
                        "untied_lm_head_additional_fp32_bytes": int(vocab_size) * int(width) * 4,
                    }
                    for width in config["lm_head_cost_widths"]
                ],
            }
        )
    baseline_throughput = candidates[0]["throughput_probe"]["tokens_per_second_median"]
    for candidate in candidates:
        candidate["throughput_probe"]["ratio_to_4096"] = (
            candidate["throughput_probe"]["tokens_per_second_median"] / baseline_throughput
        )
    root = Path(__file__).resolve().parents[1]
    identity = config_identity(arguments.config)
    results = {
        "schema_version": "tslm.tokenizer_study_results.v1",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "path": str(arguments.config),
            "sha256": identity["sha256"],
            "lock_path": str(Path(identity["lock_path"]).relative_to(root)),
            "lock_sha256": identity["lock_sha256"],
        },
        "sample": data_file_record(arguments.sample_output),
        "manifest": {
            "path": str(arguments.manifest_output),
            "sha256": sha256_file(arguments.manifest_output),
            "manifest_id": manifest["manifest_id"],
        },
        "exodus": exodus,
        "split": {
            "train_records": len(train_records),
            "eval_records": len(eval_records),
            "leakage_groups": len(validate_leakage_splits(verified_records)),
        },
        "tokenizer_provenance": {
            "library": "tokenizers",
            "library_version": __import__("tokenizers").__version__,
            **dict(config["tokenizer"]),
            "special_tokens": list(config["special_tokens"]),
            "training_split_only": True,
        },
        "candidates": candidates,
        "caveats": [
            "The compact sample is descriptive and deliberately not a natural-corpus proxy.",
            "All fixture records are generated; no natural-language capability claim follows.",
            "Throughput is a five-step local probe, not the backend shootout.",
        ],
    }
    results_path = arguments.artifacts_dir / "results.json"
    write_json_atomic(results_path, results)
    outputs = file_records(
        [arguments.sample_output, arguments.manifest_output, *tokenizer_paths, results_path],
        base=root,
    )
    receipt = build_receipt(
        receipt_type="tokenizer_study",
        repo_root=root,
        command=" ".join(os.fsdecode(item) for item in sys.argv),
        seed=int(config["seed"]),
        configs=[results["config"]],
        inputs=[exodus],
        outputs=outputs,
        metrics={
            "records": len(verified_records),
            "train_records": len(train_records),
            "eval_records": len(eval_records),
            "candidate_vocab_sizes": list(config["candidate_vocab_sizes"]),
        },
        caveats=results["caveats"],
    )
    write_json_atomic(arguments.artifacts_dir / "receipt.json", receipt)
    print(
        json.dumps(
            {
                "sample_sha256": sha256_file(arguments.sample_output),
                "records": len(verified_records),
                "vocab_sizes": [item["observed_vocab_size"] for item in candidates],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
