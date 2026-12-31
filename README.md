# VLA_Reasoning_ECoT

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `control.action_policy` |
| Learning paradigm (method) | multi-stage (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | BridgeData V2 episodes (LeRobot conversion), open loop |
| Verdict | **pass** - below the mean action, repeated outputs equal |
| Metric | normalised action error, open loop (lower is better) = **0.341** (reference: chance / trivial baseline = 0.7453) |
| Compute | 0.298 GPU-h on one RTX 4090, seed 777 |


## Notes

ECoT (Zawalski et al. 2024) on OpenVLA 7B: written plan, sub-task, move and object positions before the action tokens; weights Embodied-CoT/ecot-openvla-7b-bridge; 60 frames of 10 Bridge episodes; error per dimension [0.28, 0.27, 0.3, 0.33, 0.51, 0.43, 0.27], correlation [0.89, 0.9, 0.89, 0.85, 0.67, 0.79, 0.73]; peak VRAM 14.1 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/bridge4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/bridge4.py --model ecot
python - <<'EOF'
import json; print(json.load(open("runs/vla4_ecot/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
