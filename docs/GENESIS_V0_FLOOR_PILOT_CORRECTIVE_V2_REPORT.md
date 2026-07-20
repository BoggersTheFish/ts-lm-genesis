# Genesis v0 corrective floor-pilot report

Corrective gate result: **PASS**.

The original v1 gate remains FAIL. This is the single allowed corrective pilot, restricted to auxiliary validation sampling. It reuses the exact v1 final checkpoints and performs no optimization.

## Frozen correction

- Corrective config: `genesis_v0_floor_pilot_corrective_v2`.
- Validation units: 692 (every frozen validation unit).
- Verifier targets: `{"0": 827, "1": 93, "2": 62}`.
- Tension targets: `{"0.0": 672, "1.0": 310}`.
- All v1 thresholds, training evidence, generation cases, parsers, and final-checkpoint policy are unchanged.

## Auxiliary result

Verifier accuracy is 1.000000; prediction counts are `{"0": 827, "1": 93, "2": 62}`; class recalls are `{"0": 1.0, "1": 1.0, "2": 1.0}`; correct-class probability standard deviation is 0.000309261.

Tension Brier score is 0.116974, ECE is 0.084321, binary accuracy is 0.842159, and probability standard deviation is 0.335926348.

## Reapplied gate

- PASS — `A_next_token_only:validation_loss_ratio`: observed `0.30995511508461526`, required `<= 0.9`.
- PASS — `A_next_token_only:validation_loss_improvement`: observed `5.783265403285623`, required `>= 0.5`.
- PASS — `A_next_token_only:semantic_response_validity`: observed `0.99`, required `>= 0.1`.
- PASS — `A_next_token_only:token_answer_accuracy`: observed `0.4053448275862069`, required `>= 0.05`.
- PASS — `A_next_token_only:resume_exact`: observed `{'checkpoint': '/mnt/ts-data/tslm-genesis/checkpoints/genesis-v0-floor-pilot-v1/A_next_token_only/step_002048.pt', 'checkpoint_sha256': '0898c4599f8711c760f05e6d54d3a4c68de395bf359cc5e1c1415af9505efcea', 'exact_state_sha256': '65f9e9056cd2c327e9df5f18bb00b8cc17c682074a70a5368e90447a16ea0a61', 'learning_rate': 0.0002323804027545769, 'metrics_exact': True, 'passed': True, 'probed_next_step': 2049, 'unit': {'domain': 'general_english_natural', 'record_indices': [5624, 5625], 'unit_index': 180}}`, required `True`.
- PASS — `A_next_token_only:finite_training_metrics`: observed `False`, required `False`.
- PASS — `B_verifier_grounded_semantic_orbit:validation_loss_ratio`: observed `0.31099257141259695`, required `<= 0.9`.
- PASS — `B_verifier_grounded_semantic_orbit:validation_loss_improvement`: observed `5.774570482969285`, required `>= 0.5`.
- PASS — `B_verifier_grounded_semantic_orbit:semantic_response_validity`: observed `0.99`, required `>= 0.1`.
- PASS — `B_verifier_grounded_semantic_orbit:token_answer_accuracy`: observed `0.375`, required `>= 0.05`.
- PASS — `B_verifier_grounded_semantic_orbit:resume_exact`: observed `{'checkpoint': '/mnt/ts-data/tslm-genesis/checkpoints/genesis-v0-floor-pilot-v1/B_verifier_grounded_semantic_orbit/step_002048.pt', 'checkpoint_sha256': '5112eea2db59ad522983bc020ed706a54e85a6c5a4cbf741eea252f7ef39cb11', 'exact_state_sha256': 'b50a24395fcb2e0f62b9f0f647ca11b426d7f8087030ebdee842788e5a82138a', 'learning_rate': 0.0002323804027545769, 'metrics_exact': True, 'passed': True, 'probed_next_step': 2049, 'unit': {'domain': 'general_english_natural', 'record_indices': [5624, 5625], 'unit_index': 180}}`, required `True`.
- PASS — `B_verifier_grounded_semantic_orbit:finite_training_metrics`: observed `False`, required `False`.
- PASS — `paired:meaningful_verifier_tier`: observed `0.26`, required `>= 0.1`.
- PASS — `B_verifier_grounded_semantic_orbit:gradient_norm_verifier_head_nonzero`: observed `4.629095567783302`, required `> 1e-12`.
- PASS — `B_verifier_grounded_semantic_orbit:gradient_norm_verifier_head_positive_steps`: observed `1843`, required `> 0`.
- PASS — `B_verifier_grounded_semantic_orbit:gradient_norm_tension_head_nonzero`: observed `1.9275320189901322`, required `> 1e-12`.
- PASS — `B_verifier_grounded_semantic_orbit:gradient_norm_tension_head_positive_steps`: observed `1843`, required `> 0`.
- PASS — `B_verifier_grounded_semantic_orbit:verifier_predictions_nonconstant`: observed `0.0003092612982679499`, required `>= 0.0001`.
- PASS — `B_verifier_grounded_semantic_orbit:tension_predictions_nonconstant`: observed `0.33592634754343337`, required `>= 0.0001`.
- PASS — `B_verifier_grounded_semantic_orbit:verifier_targets_nonconstant`: observed `{'0': 827, '1': 93, '2': 62}`, required `all three frozen classes`.
- PASS — `B_verifier_grounded_semantic_orbit:tension_targets_nonconstant`: observed `{'0.0': 672, '1.0': 310}`, required `both frozen classes`.

The capability floor is cleared and formal-run freezing is authorized. This does not predict or constitute the primary Genesis result.
