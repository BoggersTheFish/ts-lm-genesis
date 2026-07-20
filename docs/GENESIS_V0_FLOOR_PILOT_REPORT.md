# Genesis v0 capability-floor pilot report

Gate result: **FAIL**.

This paired pilot is a capability and plumbing gate only. It is not the preregistered six-run scientific comparison and supports no objective-advantage, language-competence, or reasoning claim.

## Frozen inputs

- `configs/genesis_v0_floor_pilot_baseline.json` — `06ef368247157a061621f307a506b1c7831ad690898b36d3411be60b27eb12fe` (A_next_token_only).
- `configs/genesis_v0_floor_pilot_ts_objective.json` — `9b45e1468a6f885b671c5d82ece9799fd128c661d4e2666e6e319e128800860b` (B_verifier_grounded_semantic_orbit).
- Corpus manifest: `ef4d5f45995d5a999e12bb558439ed26adac25a7a29487caa5d889338cfc49fb`.
- Tokenizer: `dad54e1748fc8e13ed6b76ea3dc17c62f6f746d75ce2369ac0c3212f737b682e`.
- Tokenized units: `c320b708911abb980fc684bb410b954f03dd0fe2cad7f2cdb9af348ed51a2c58`.
- Paired seed/order: 101 / `73651a3653e7738e5c954bc7c64c6d742527cbe4c256907295e164b5804fc6c1`.

## Results

| Arm | Initial val loss | Final val loss | Ratio | Strict validity | Token answer | Component verifier | Exact verifier | Orbit flip | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A_next_token_only | 8.3810 | 2.5977 | 0.3100 | 0.9900 | 0.4053 | 0.2600 | 0.2550 | 0.2250 | 2930.6 |
| B_verifier_grounded_semantic_orbit | 8.3810 | 2.6064 | 0.3110 | 0.9900 | 0.3750 | 0.2450 | 0.2400 | 0.2000 | 2885.8 |

## Auxiliary diagnostics

The TS verifier head had validation accuracy 1.0000, target counts `{"0": 36}`, prediction counts `{"0": 36}`, and correct-class probability standard deviation 0.000051.

The tension head had validation Brier score 0.0850, ECE 0.1185, probability standard deviation 0.085636, and target counts `{"0.0": 32, "1.0": 4}`. Both auxiliary heads received nonzero gradients. Exact checkpoint resume matched for both arms.

## Gate checks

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
- FAIL — `B_verifier_grounded_semantic_orbit:verifier_predictions_nonconstant`: observed `5.096674476166155e-05`, required `>= 0.0001`.
- PASS — `B_verifier_grounded_semantic_orbit:tension_predictions_nonconstant`: observed `0.08563569466415483`, required `>= 0.0001`.
- FAIL — `B_verifier_grounded_semantic_orbit:verifier_targets_nonconstant`: observed `{'0': 36}`, required `all three frozen classes`.
- PASS — `B_verifier_grounded_semantic_orbit:tension_targets_nonconstant`: observed `{'0.0': 32, '1.0': 4}`, required `both frozen classes`.

Exact evaluation was retained even where lower-resolution diagnostics were informative. The formal six-run experiment remains blocked. At most one versioned corrective pilot is permitted.
