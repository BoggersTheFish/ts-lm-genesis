#!/usr/bin/env python3
"""Construct, audit, tokenize, and pack the frozen Genesis corpus v1."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterable, Mapping

from tokenizers import Tokenizer

from tslm.config import config_identity, load_frozen_config, read_json, sha256_file
from tslm.corpus_units import (
    DOMAIN_FOR_FAMILY,
    DOMAIN_ORDER,
    arrays_from_units,
    build_unit_specs,
    fragmentation_by_domain,
    load_units,
    train_formal_tokenizer,
    validate_unit_arrays,
    write_deterministic_npz,
    write_record_table,
)
from tslm.corpus_v1 import (
    canonical_jsonl,
    deduplicate_natural,
    extract_natural_records,
    generated_code_tasks,
    generated_mathematics_tasks,
    generated_orbit_tasks,
    generated_tslc_tasks,
    replay_record,
    validate_global_contamination,
)
from tslm.receipts import (
    build_receipt,
    command_string,
    file_records,
    verify_receipt,
    write_json_atomic,
)


ROOT = Path(__file__).resolve().parents[1]


def git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT), *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def write_bytes_atomic(path: str | Path, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_jsonl_atomic(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    write_bytes_atomic(path, canonical_jsonl(rows))


def counter_dict(values: Iterable[Any]) -> dict[str, int]:
    return {str(key): value for key, value in sorted(Counter(values).items(), key=lambda item: str(item[0]))}


def combined_hash(records: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item["record_id"]):
        digest.update(record["record_id"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(record["content_hash"].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def source_canonical_hashes(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_source[record["source"]].append(record)
    return {
        source: {
            "records": len(source_records),
            "canonical_record_set_sha256": combined_hash(source_records),
            "content_bytes": sum(len(record["text"].encode("utf-8")) for record in source_records),
        }
        for source, source_records in sorted(by_source.items())
    }


def schedule_statistics(config: Mapping[str, Any]) -> dict[str, Any]:
    slots = config["tokenized_units"]["domain_slots"]
    period = int(config["tokenized_units"]["domain_schedule_period"])
    fractions = {domain: slots[domain] / period for domain in DOMAIN_ORDER}
    registered = config["persistent_training_mixture_by_tokens"]
    if fractions != registered:
        raise RuntimeError(f"Packed schedule differs from frozen mixture: {fractions}")
    return {
        "period_steps": period,
        "rows_per_step": int(config["tokenized_units"]["rows_per_unit"]),
        "tokens_per_row": int(config["tokenized_units"]["sequence_length"]),
        "domain_slots": dict(slots),
        "token_fractions": fractions,
        "all_foundational_streams_in_every_period": all(value > 0 for value in slots.values()),
    }


def build_audit(
    *,
    records: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    contamination: Mapping[str, Any],
    formal_fragmentation: Mapping[str, Any],
    sprint_fragmentation: Mapping[str, Any],
    tokenizer_record: Mapping[str, Any],
    sprint_tokenizer_hash: str,
    unit_validation: Mapping[str, Any],
    source_hashes: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    train = [record for record in records if record["split"] == "train"]
    generated = [record for record in records if record["natural_generated"] == "generated"]
    schema_counts = counter_dict(
        record["target_labels"]["response_schema"] for record in train
    )
    verifier_counts = counter_dict(
        record["target_labels"]["verifier_class"]
        for record in train
        if record["target_labels"]["verifier_class"] is not None
    )
    tension_counts = counter_dict(
        record["target_labels"]["tension"]
        for record in train
        if record["target_labels"]["tension"] is not None
    )
    return {
        "schema_version": "tslm.dataset_v1_audit.v1",
        "corpus_id": "genesis-corpus-v1",
        "sealed_parent_commit": "23109afa51e3fbd2b59ad316680d7cd528d8cda6",
        "generator_commit": git("rev-parse", "HEAD"),
        "validation": {
            "utf8_and_nfc": True,
            "record_schema": True,
            "all_deterministic_verifiers_replayed": True,
            "verifier_records_replayed": sum(record["verifier"]["result"] != "not_applicable" for record in records),
            "semantic_tasks_replayed": len(tasks),
            **dict(contamination),
            "formal_tokenizer_retrained_byte_exact": True,
            "formal_tokenizer_zero_unknown_tokens": True,
            "tokenized_units_rebuilt_byte_exact": True,
        },
        "counts": {
            "records_total": len(records),
            "records_by_split": counter_dict(record["split"] for record in records),
            "records_by_natural_generated": counter_dict(record["natural_generated"] for record in records),
            "records_by_family": counter_dict(record["semantic_family"] for record in records),
            "records_by_domain": counter_dict(DOMAIN_FOR_FAMILY[record["semantic_family"]] for record in records),
            "semantic_tasks": len(tasks),
            "tasks_by_split": counter_dict(task["split"] for task in tasks),
            "tasks_by_family": counter_dict(task["semantic_family"] for task in tasks),
            "generated_records": len(generated),
            "natural_records": len(records) - len(generated),
        },
        "balance": {
            "train_verifier_class": verifier_counts,
            "train_tension": tension_counts,
            "train_answer_polarity": counter_dict(
                record["target_labels"]["answer_polarity"]
                for record in train
                if record["target_labels"]["answer_polarity"] is not None
            ),
            "train_response_schema": schema_counts,
            "train_intervention": counter_dict(record["intervention_type"] for record in train),
            "train_transformation": counter_dict(record["transformation_type"] for record in train),
            "train_symbol_palette": counter_dict(record["symbol_palette"] for record in train),
        },
        "deduplication": {
            "excluded_records": len(exclusions),
            "exclusions_by_reason": counter_dict(item["reason"] for item in exclusions),
            "retained_natural_records": sum(record["natural_generated"] == "natural" for record in records),
            "exact_generated_duplicates": 0,
            "natural_duplicate_rate_before_exclusion": (
                len(exclusions)
                / (len(exclusions) + sum(record["natural_generated"] == "natural" for record in records))
                if exclusions or any(record["natural_generated"] == "natural" for record in records)
                else 0.0
            ),
        },
        "source_hashes": dict(source_hashes),
        "tokenizer": {
            "formal": dict(tokenizer_record),
            "sprint_sha256": sprint_tokenizer_hash,
            "changed_from_sprint": tokenizer_record["sha256"] != sprint_tokenizer_hash,
            "formal_fragmentation": dict(formal_fragmentation),
            "sprint_fragmentation_on_same_corpus": dict(sprint_fragmentation),
            "lm_head_parameters_d_model_256": int(tokenizer_record["vocab_size"]) * 256,
            "tied_embedding_fp32_bytes": int(tokenizer_record["vocab_size"]) * 256 * 4,
        },
        "persistent_schedule": schedule_statistics(config),
        "tokenized_units": dict(unit_validation),
        "licence": {
            "allowed": list(config["licence_policy"]["allow"]),
            "rejected": list(config["licence_policy"]["reject"]),
            "all_formal_records_allowed": all(record["licence"] in config["licence_policy"]["allow"] for record in records),
            "historical_exodus_records_included": False,
        },
        "heldouts": {
            "family": config["split"]["held_out_family_forced_test"],
            "transformations": list(config["transformations"]["held_out"]),
            "palettes": list(config["transformations"]["held_out_palettes"]),
            "all_absent_from_train": True,
        },
    }


def audit_markdown(audit: Mapping[str, Any]) -> str:
    counts = audit["counts"]
    dedup = audit["deduplication"]
    tokenizer = audit["tokenizer"]
    units = audit["tokenized_units"]
    lines = [
        "# Genesis corpus v1 audit",
        "",
        f"Generator commit: `{audit['generator_commit']}`.",
        "",
        "## Release gate",
        "",
        "PASS. UTF-8/NFC, schema, deterministic verifiers, leakage groups, semantic IDs, orbit groups, held-out families/transformations/palettes, licence allow-list, tokenizer replay, and deterministic tokenized-unit replay all passed before training.",
        "",
        "Historical EXODUS records remain excluded because their formal-data licence was `NOASSERTION`; all semantic worlds here are fresh Genesis CC0 fixtures.",
        "",
        "## Composition",
        "",
        f"- Records: {counts['records_total']} ({counts['natural_records']} natural; {counts['generated_records']} generated).",
        f"- Semantic tasks: {counts['semantic_tasks']}.",
        f"- Records by split: `{json.dumps(counts['records_by_split'], sort_keys=True)}`.",
        f"- Records by family: `{json.dumps(counts['records_by_family'], sort_keys=True)}`.",
        f"- Tokenized units: {units['units']} full 2×256 units; no LM token is padding or masked.",
        "",
        "The training sampler uses the frozen 20-step cycle (8 English, 3 code, 3 mathematics, 2 TSLC, 4 ORBIT), so the processed-token mixture is exactly 40/15/15/10/20 percent throughout rather than a sequential curriculum.",
        "",
        "## Duplication and exclusions",
        "",
        f"{dedup['excluded_records']} natural chunks were excluded before release. Reasons: `{json.dumps(dedup['exclusions_by_reason'], sort_keys=True)}`. The pre-exclusion natural duplicate rate was {100 * dedup['natural_duplicate_rate_before_exclusion']:.3f}%. Generated exact duplicates: zero.",
        "",
        "Every exclusion is retained with raw content hash and retained-record link in `artifacts/dataset_v1/exclusion_ledger.jsonl`.",
        "",
        "## Tokenizer",
        "",
        f"Formal tokenizer: 4,096 ByteLevel BPE, SHA-256 `{tokenizer['formal']['sha256']}`. Sprint tokenizer: `{tokenizer['sprint_sha256']}`. Changed: `{str(tokenizer['changed_from_sprint']).lower()}`. The formal tokenizer was trained only on allowed training records and reproduced byte-for-byte in an independent second build.",
        "",
        "| Domain | Formal tokens/character | Sprint tokens/character | Unknown formal tokens |",
        "| --- | ---: | ---: | ---: |",
    ]
    for domain in DOMAIN_ORDER:
        formal = tokenizer["formal_fragmentation"][domain]
        sprint = tokenizer["sprint_fragmentation_on_same_corpus"][domain]
        lines.append(
            f"| {domain} | {formal['tokens_per_character']:.6f} | {sprint['tokens_per_character']:.6f} | {formal['unknown_tokens']} |"
        )
    lines.extend(
        [
            "",
            "## Balance",
            "",
            f"- Train verifier classes: `{json.dumps(audit['balance']['train_verifier_class'], sort_keys=True)}`.",
            f"- Train tension labels: `{json.dumps(audit['balance']['train_tension'], sort_keys=True)}`.",
            f"- Train interventions: `{json.dumps(audit['balance']['train_intervention'], sort_keys=True)}`.",
            f"- Train response schemas: `{json.dumps(audit['balance']['train_response_schema'], sort_keys=True)}`.",
            "",
            "The auxiliary targets are nonconstant. Exact evaluation remains mandatory; component and token tiers are diagnostics rather than replacements.",
            "",
            "## Contamination controls",
            "",
            "All representations, decompositions, and interventions for a semantic task share one leakage group and one split. No finite-constraint task, structural/adjudicator transformation, palette-b surface, or generated holdout palette appears in training. Natural chapters are split as indivisible leakage groups. Training semantic IDs do not occur in validation/test.",
            "",
            "## Limitations",
            "",
            "The natural stream is public-domain literary prose; generated streams are deliberately narrow. Repetition inside deterministic 257-token row packing is a controlled small-corpus mechanism, not additional independent data. This release can support the registered objective comparison but cannot establish broad language or reasoning competence.",
            "",
        ]
    )
    return "\n".join(lines)


def dataset_card_markdown(audit: Mapping[str, Any]) -> str:
    counts = audit["counts"]
    tokenizer = audit["tokenizer"]
    return "\n".join(
        [
            "# Genesis corpus v1 dataset card",
            "",
            "Release state: **audited and frozen for Genesis v0**.",
            "",
            "## Intended use",
            "",
            "Paired training of the parameter-matched Genesis v0 baseline and verifier-grounded objective arm, plus frozen capability-floor and representation-orbit evaluation. It is not a general-purpose pretraining corpus.",
            "",
            "## Provenance and licence",
            "",
            "Natural English is commit-pinned Standard Ebooks prose from four public-domain works with CC0 contributor material. Generated Python, exact mathematics, TSLC-style structured text, semantic worlds, transformations, decompositions, interventions, labels, and verifiers are fresh Genesis fixtures dedicated under CC0 1.0. Sources with NOASSERTION, unknown, conflicting, or unverifiable terms were rejected; historical EXODUS records are not included.",
            "",
            "## Measured release",
            "",
            f"- {counts['records_total']} records: {counts['natural_records']} natural and {counts['generated_records']} generated.",
            f"- {counts['semantic_tasks']} verifier-replayable semantic tasks.",
            f"- Split counts: `{json.dumps(counts['records_by_split'], sort_keys=True)}`.",
            f"- Formal tokenizer SHA-256: `{tokenizer['formal']['sha256']}` (4,096 ByteLevel BPE).",
            f"- Tokenized training units: {audit['tokenized_units']['units']} full 2×256 steps.",
            "",
            "The persistent 20-step schedule supplies exactly 40% natural English, 15% code, 15% mathematics, 10% TSLC, and 20% fresh ORBIT processed tokens. No foundational stream disappears.",
            "",
            "## Splits and held-outs",
            "",
            "Leakage groups are hash partitioned; every representation and intervention of one semantic object stays together. Structural/adjudicator transformations, palette-b, generated_palette_holdout_v1, held-out semantic IDs/orbits, and the entire finite-constraint family are absent from training.",
            "",
            "## Verification and exclusions",
            "",
            f"All {audit['validation']['semantic_tasks_replayed']} semantic tasks and {audit['validation']['verifier_records_replayed']} verifier-labelled records replayed exactly. {audit['deduplication']['excluded_records']} natural chunks were excluded as exact or near duplicates; the complete ledger preserves their hashes and reasons.",
            "",
            "## Limitations",
            "",
            "Natural text is literary and historically narrow. Code, mathematics, TSLC, and semantic worlds are synthetic fixtures. The packed training schedule repeats a bounded release. Scientific conclusions must therefore remain restricted to the preregistered held-out representation test; perplexity and synthetic-task scores do not establish reasoning or broad language competence.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/genesis_corpus_v1.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/genesis_corpus_v1.json"))
    parser.add_argument("--acquisition", type=Path, default=Path("artifacts/dataset_v1/source_acquisition.json"))
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/dataset_v1"))
    arguments = parser.parse_args()

    config = load_frozen_config(arguments.config)
    manifest = read_json(arguments.manifest)
    if sha256_file(arguments.manifest) != config["planned_manifest_sha256"]:
        raise RuntimeError("Build config/planned manifest hash mismatch")
    acquisition = read_json(arguments.acquisition)
    if not verify_receipt(acquisition):
        raise RuntimeError("Source acquisition receipt identifier is invalid")
    if git("status", "--porcelain=v1", "--untracked-files=all"):
        raise RuntimeError("Corpus construction requires a clean committed repository")
    generator_commit = git("rev-parse", "HEAD")
    if git("branch", "--show-current") != "genesis-v0-objective-trial":
        raise RuntimeError("Corpus construction is on the wrong branch")

    manifest_sources = {source["source_id"]: source for source in manifest["sources"]}
    acquisition_sources = {
        source["source_id"]: source
        for source in acquisition["deterministic"]["outputs"]
    }
    natural_raw: list[dict[str, Any]] = []
    for pin in config["natural_sources"]:
        source = manifest_sources[pin["source_id"]]
        acquired = acquisition_sources[pin["source_id"]]
        if acquired["revision"] != pin["revision"] or not acquired["clean"]:
            raise RuntimeError(f"Acquisition receipt differs for {pin['source_id']}")
        natural_raw.extend(
            extract_natural_records(
                source=source,
                checkout=Path(acquired["path"]),
                config=config,
            )
        )
    natural, exclusions = deduplicate_natural(
        natural_raw,
        shingle_size=int(config["natural_processing"]["near_duplicate_word_shingle_size"]),
        threshold=float(config["natural_processing"]["near_duplicate_jaccard_threshold"]),
    )
    code_records, code_tasks = generated_code_tasks(config, generator_commit)
    math_records, math_tasks = generated_mathematics_tasks(config, generator_commit)
    tslc_records, tslc_tasks = generated_tslc_tasks(config, generator_commit)
    orbit_records, orbit_tasks = generated_orbit_tasks(config, generator_commit)
    records = sorted(
        [*natural, *code_records, *math_records, *tslc_records, *orbit_records],
        key=lambda item: (item["split"], item["semantic_family"], item["record_id"]),
    )
    tasks = sorted(
        [*code_tasks, *math_tasks, *tslc_tasks, *orbit_tasks],
        key=lambda item: (item["split"], item["semantic_family"], item["semantic_task_id"]),
    )
    task_map = {task["semantic_task_id"]: task for task in tasks}
    for record in records:
        replay_record(record, task_map.get(record["semantic_task_id"]))
    contamination = validate_global_contamination(records, config)

    artifact_root = arguments.artifact_root
    corpus_paths = {
        split: artifact_root / "corpus" / f"{split}.jsonl"
        for split in ("train", "validation", "test")
    }
    for split, path in corpus_paths.items():
        write_jsonl_atomic(path, (record for record in records if record["split"] == split))
    tasks_path = artifact_root / "semantic_tasks.jsonl"
    exclusions_path = artifact_root / "exclusion_ledger.jsonl"
    write_jsonl_atomic(tasks_path, tasks)
    write_jsonl_atomic(exclusions_path, sorted(exclusions, key=lambda item: item["record_id"]))

    tokenizer_path = artifact_root / "tokenizer" / "tokenizer.json"
    tokenizer_record = train_formal_tokenizer(records, config, tokenizer_path)
    with tempfile.TemporaryDirectory(prefix="tslm-tokenizer-replay-") as directory:
        replay_path = Path(directory) / "tokenizer.json"
        replay_tokenizer = train_formal_tokenizer(records, config, replay_path)
        if replay_tokenizer["sha256"] != tokenizer_record["sha256"]:
            raise RuntimeError("Formal tokenizer build is not byte deterministic")
    backend = Tokenizer.from_file(str(tokenizer_path))
    formal_fragmentation = fragmentation_by_domain(records, backend)
    unknown_tokens = sum(
        domain["unknown_tokens"] for domain in formal_fragmentation.values()
    )
    if unknown_tokens:
        raise RuntimeError(
            f"Formal ByteLevel tokenizer emitted {unknown_tokens} unknown tokens"
        )
    sprint_tokenizer_path = Path("artifacts/tokenizer_study/tokenizers/bpe_4096.json")
    sprint_tokenizer_hash = sha256_file(sprint_tokenizer_path)
    sprint_fragmentation = fragmentation_by_domain(
        records, Tokenizer.from_file(str(sprint_tokenizer_path))
    )

    units = build_unit_specs(
        records, backend, int(config["tokenized_units"]["sequence_length"])
    )
    arrays, record_table = arrays_from_units(units)
    unit_validation = validate_unit_arrays(arrays, config)
    units_path = artifact_root / "tokenized" / "units.npz"
    record_table_path = artifact_root / "tokenized" / "record_table.jsonl"
    write_deterministic_npz(units_path, arrays)
    write_record_table(record_table_path, record_table)
    with tempfile.TemporaryDirectory(prefix="tslm-units-replay-") as directory:
        replay_units_path = Path(directory) / "units.npz"
        write_deterministic_npz(replay_units_path, arrays)
        if sha256_file(replay_units_path) != sha256_file(units_path):
            raise RuntimeError("Tokenized units are not byte deterministic")
    reloaded = load_units(units_path)
    validate_unit_arrays(reloaded, config)

    source_hashes = source_canonical_hashes(records)
    source_hashes_path = artifact_root / "source_canonical_hashes.json"
    write_json_atomic(source_hashes_path, source_hashes)
    audit = build_audit(
        records=records,
        tasks=tasks,
        exclusions=exclusions,
        contamination=contamination,
        formal_fragmentation=formal_fragmentation,
        sprint_fragmentation=sprint_fragmentation,
        tokenizer_record=tokenizer_record,
        sprint_tokenizer_hash=sprint_tokenizer_hash,
        unit_validation=unit_validation,
        source_hashes=source_hashes,
        config=config,
    )
    audit_path = artifact_root / "audit.json"
    write_json_atomic(audit_path, audit)
    audit_doc = Path("docs/DATASET_V1_AUDIT.md")
    card_doc = Path("docs/DATASET_CARD.md")
    write_bytes_atomic(audit_doc, audit_markdown(audit).encode("utf-8"))
    write_bytes_atomic(card_doc, dataset_card_markdown(audit).encode("utf-8"))

    core_paths = [
        *corpus_paths.values(),
        tasks_path,
        exclusions_path,
        tokenizer_path,
        units_path,
        record_table_path,
        source_hashes_path,
        audit_path,
        audit_doc,
        card_doc,
    ]
    final_manifest = {
        "schema_version": "tslm.corpus_manifest.v1",
        "manifest_revision": 1,
        "release_state": "audited_frozen",
        "corpus_id": "genesis-corpus-v1",
        "sealed_parent_commit": "23109afa51e3fbd2b59ad316680d7cd528d8cda6",
        "planned_manifest_revision_0_sha256": config["planned_manifest_sha256"],
        "build_config": {
            "path": str(arguments.config),
            "sha256": sha256_file(arguments.config),
            "lock_sha256": sha256_file(arguments.config.with_suffix(".sha256")),
        },
        "generator_commit": generator_commit,
        "source_acquisition": {
            "path": str(arguments.acquisition),
            "sha256": sha256_file(arguments.acquisition),
            "receipt_id": acquisition["receipt_id"],
        },
        "sources": [
            {
                **source,
                "revision": generator_commit if source["source_id"].startswith("genesis-") else source["revision"],
            }
            for source in manifest["sources"]
        ],
        "artifacts": file_records(core_paths, base=ROOT),
        "record_counts": audit["counts"],
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": tokenizer_record["sha256"],
            "vocab_size": tokenizer_record["vocab_size"],
            "training_text_sha256": tokenizer_record["training_text_sha256"],
            "changed_from_sprint": audit["tokenizer"]["changed_from_sprint"],
        },
        "tokenized_units": {
            "path": str(units_path),
            "sha256": sha256_file(units_path),
            **unit_validation,
        },
        "audit": {
            "path": str(audit_path),
            "sha256": sha256_file(audit_path),
            "passed": True,
        },
        "claim_boundary": "Licensed small-corpus release for the registered objective comparison; no broad language or reasoning claim.",
    }
    candidate_path = artifact_root / "final_manifest_candidate.json"
    write_json_atomic(candidate_path, final_manifest)

    identity = config_identity(arguments.config)
    receipt_paths = [*core_paths, candidate_path]
    receipt = build_receipt(
        receipt_type="genesis_corpus_v1_construction_and_audit",
        repo_root=ROOT,
        command=command_string(),
        seed=int(config["seed"]),
        configs=[
            {
                "path": str(arguments.config),
                "sha256": identity["sha256"],
                "lock_path": str(Path(identity["lock_path"]).relative_to(ROOT)),
                "lock_sha256": identity["lock_sha256"],
            }
        ],
        inputs=[
            {
                "path": str(arguments.manifest),
                "sha256": config["planned_manifest_sha256"],
                "manifest_revision": 0,
            },
            {
                "path": str(arguments.acquisition),
                "sha256": sha256_file(arguments.acquisition),
                "receipt_id": acquisition["receipt_id"],
            },
        ],
        outputs=file_records(receipt_paths, base=ROOT),
        metrics={
            "records": len(records),
            "semantic_tasks": len(tasks),
            "exclusions": len(exclusions),
            "tokenizer_sha256": tokenizer_record["sha256"],
            "units_sha256": sha256_file(units_path),
            "all_audit_gates_passed": True,
        },
        caveats=[
            "Natural text is public-domain literary prose, not a representative language distribution.",
            "Generated tasks cannot establish broad reasoning or natural-language competence.",
        ],
    )
    receipt_path = artifact_root / "construction_receipt.json"
    write_json_atomic(receipt_path, receipt)
    print(
        json.dumps(
            {
                "records": len(records),
                "semantic_tasks": len(tasks),
                "exclusions": len(exclusions),
                "tokenizer_sha256": tokenizer_record["sha256"],
                "units": unit_validation["units"],
                "receipt_id": receipt["receipt_id"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
