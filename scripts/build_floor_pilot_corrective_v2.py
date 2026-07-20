#!/usr/bin/env python3
"""Freeze all validation units for the single corrective auxiliary audit."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from tslm.config import load_frozen_config, sha256_file
from tslm.corpus_units import (
    DOMAIN_ORDER,
    arrays_from_units,
    build_unit_specs,
    write_deterministic_npz,
    write_record_table,
)
from tslm.genesis_eval import load_corpus_records
from tslm.experiment import verify_release_manifest
from tslm.receipts import build_receipt, command_string, file_records, write_json_atomic


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent-config",
        type=Path,
        default=Path("configs/genesis_v0_floor_pilot_ts_objective.json"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("artifacts/floor_pilot_v2")
    )
    arguments = parser.parse_args()
    parent = load_frozen_config(arguments.parent_config)
    corpus_manifest_path = Path(parent["data"]["manifest_path"])
    if sha256_file(corpus_manifest_path) != parent["data"]["manifest_sha256"]:
        raise RuntimeError("Corrective audit corpus manifest hash differs")
    corpus_manifest = verify_release_manifest(corpus_manifest_path)
    if (
        corpus_manifest["tokenized_units"]["sha256"]
        != parent["data"]["units_sha256"]
        or corpus_manifest["tokenizer"]["sha256"]
        != parent["tokenizer"]["sha256"]
        or sha256_file(parent["tokenizer"]["path"])
        != parent["tokenizer"]["sha256"]
    ):
        raise RuntimeError("Corrective audit corpus/tokenizer identity differs")
    records = load_corpus_records(parent["data"]["artifact_root"])
    backend = Tokenizer.from_file(str(parent["tokenizer"]["path"]))
    specs = build_unit_specs(
        records,
        backend,
        int(parent["model"]["context_length"]),
        split="validation",
    )
    arrays, table = arrays_from_units(specs)
    units_path = arguments.output_root / "validation_aux_units.npz"
    table_path = arguments.output_root / "validation_record_table.jsonl"
    write_deterministic_npz(units_path, arrays)
    write_record_table(table_path, table)
    verifier = arrays["verifier_targets"]
    verifier = verifier[verifier != -100]
    tension = arrays["tension_targets"]
    tension = tension[np.isfinite(tension)]
    domain_counts = {
        domain: int(np.sum(arrays["domain_ids"] == index))
        for index, domain in enumerate(DOMAIN_ORDER)
    }
    manifest = {
        "schema_version": "tslm.floor_pilot_aux_audit_manifest.v2",
        "manifest_id": "genesis-v0-floor-pilot-v2-all-validation-units",
        "frozen": True,
        "parent_failed_pilot": "genesis-v0-floor-pilot-v1",
        "selection": "every deterministic validation unit from frozen corpus v1",
        "corpus_manifest_sha256": parent["data"]["manifest_sha256"],
        "tokenizer_sha256": parent["tokenizer"]["sha256"],
        "parent_units_sha256": parent["data"]["units_sha256"],
        "units": {
            "path": str(units_path),
            "sha256": sha256_file(units_path),
            "shape": list(arrays["input_ids"].shape),
            "count": int(len(arrays["input_ids"])),
            "domain_counts": domain_counts,
        },
        "record_table": {
            "path": str(table_path),
            "sha256": sha256_file(table_path),
            "records": len(table),
        },
        "label_counts": {
            "verifier": {
                str(key): value
                for key, value in sorted(Counter(map(int, verifier)).items())
            },
            "tension": {
                str(key): value
                for key, value in sorted(Counter(map(float, tension)).items())
            },
        },
        "change_scope": "auxiliary validation sampling only",
        "claim_boundary": "Corrective capability-floor audit; no primary scientific result.",
    }
    manifest_path = arguments.output_root / "validation_aux_manifest.json"
    write_json_atomic(manifest_path, manifest)
    receipt = build_receipt(
        receipt_type="genesis_v0_floor_pilot_v2_auxiliary_manifest_build",
        repo_root=ROOT,
        command=command_string(),
        seed=int(parent["training"]["seed"]),
        configs=[
            {
                "path": str(arguments.parent_config),
                "sha256": sha256_file(arguments.parent_config),
                "lock_sha256": sha256_file(
                    arguments.parent_config.with_suffix(".sha256")
                ),
            }
        ],
        inputs=[
            {
                "corpus_manifest_sha256": parent["data"]["manifest_sha256"],
                "tokenizer_sha256": parent["tokenizer"]["sha256"],
            }
        ],
        outputs=file_records([units_path, table_path, manifest_path], base=ROOT),
        metrics={
            "units": manifest["units"]["count"],
            "verifier_label_counts": manifest["label_counts"]["verifier"],
            "tension_label_counts": manifest["label_counts"]["tension"],
        },
        caveats=["Sampling correction only; no model output was read to build units."],
    )
    receipt_path = arguments.output_root / "build_receipt.json"
    write_json_atomic(receipt_path, receipt)
    print(
        json.dumps(
            {
                "units": manifest["units"]["count"],
                "units_sha256": manifest["units"]["sha256"],
                "manifest_sha256": sha256_file(manifest_path),
                "labels": manifest["label_counts"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
