# Paidex Post-Training

[Paidex](../README.md) · [Inference](#run-inference) · [Evaluation](README.md#evaluation-guide) · [Hand Adaptation](#hand-adaptation) · [Training](README.md#training) · [Real robots](#real-robot-post-training)

The five benchmarks and the real-robot recipes share `posttrain.launch` and `posttrain.infer`. Run the commands from the repository root in the [main environment](../README.md#installation).

## Real-robot post-training

Follow the [robot guide](adapters/robot/README.md) to pack demonstrations, collect rollouts, and score successful action segments. The [SFT recipe](../configs/robot-sft.yaml) starts from Paidex-4B. The [RL recipe](../configs/robot-rl.yaml) loads the SFT checkpoint and weights the flow loss by local progress. Use the dry run to inspect each training command.

```bash
python -m posttrain.launch --config configs/robot-sft.yaml --dry-run
python -m posttrain.launch --config configs/robot-rl.yaml --dry-run
```

Use the [robot inference example](adapters/robot/README.md#deployment) to obtain absolute palm poses and finger targets from either checkpoint.

<a id="load-checkpoint"></a>

## Run Inference

Choose `TASK` below. Save `state` and the named RGB images in `observation.npz` and the metadata in `observation.json`.

| Benchmark | `TASK` | `state` | RGB cameras | JSON fields |
| --- | --- | --- | --- | --- |
| [HandsOn](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/handson) | `handson` | 52 values | `front`, `wrist_left`, `wrist_right` | `instruction` |
| [DexJoCo-X](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/dexjoco-x) | `dexjoco-x` | `(2, 31)`, right then left | `front`, `wrist_right` | `hand`, `task_id`, `contract` |
| [DexJoCo2](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/dexjoco2) | `dexjoco2` | 31 or 62 values, right first | `front`, `wrist_right` | `task_id`, `instruction` |
| [RoboCasa-GR1](https://huggingface.co/primotion-ai/Paidex/tree/318df468ca0001867e51e976e7857894b58dc49e/weights/robocasa-gr1) | `robocasa-gr1` | 29 joints: left arm, left hand, right arm, right hand, waist | `ego_view` | `instruction` |
| [Bench2Dex](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/bench2dex) | `bench2dex` | Joint positions | `cam_stereo_left`, `cam_wrist_left`, `cam_wrist_right` | `task_id`, `instruction` |

For DexJoCo-X and DexJoCo2, add `wrist_left` for bimanual tasks. DexJoCo2 `cabinet_retrieval` uses only `front`. Use 256 × 256 RGB for DexJoCo-X and RoboCasa-GR1.

Download and check the weights, then save the first command to `command.npy`.

```bash
TASK=handson
export CFG="configs/$TASK.yaml"
hf download primotion-ai/Paidex "weights/$TASK/model.safetensors" \
  --revision 318df468ca0001867e51e976e7857894b58dc49e --local-dir .
python -m posttrain.infer --config "$CFG" --device cuda --check
python -m posttrain.infer --config "$CFG" \
  --input observation.npz --metadata observation.json --output command.npy
```

For simulator integration, combine the JSON fields with `state` and an `images` dictionary in `obs`. Pass the latest state to `plan.command` at each time step.

Request a new plan after `plan.length` commands and increment `query_index`. Reset it to zero at the start of each episode.

```python
import os
from posttrain.infer import Policy

policy = Policy(os.environ["CFG"], device="cuda")
plan = policy.predict(obs, episode_seed=seed, query_index=0)
command = plan.command(0, obs["state"])
```

## Evaluation Guide

| Benchmark | Official resources | Paidex adapter |
| --- | --- | --- |
| <a id="handson"></a>HandsOn | [Core-50](https://github.com/TsinghuaC3I/HandsOn) | [`handson/bridge.py`](adapters/handson/bridge.py) |
| <a id="dexjoco-x"></a>DexJoCo-X | [Training v1](https://github.com/dexjoco-x/DexJoCo-X-public) | [`dexjocox/policy.py`](adapters/dexjocox/policy.py) |
| <a id="dexjoco2"></a>DexJoCo2 | [Full (Sync, Vision)](https://github.com/brave-eai/dexjoco/blob/main/dexjoco2/docs/leaderboard.md) | [`dexjoco2/policy.py`](adapters/dexjoco2/policy.py) |
| <a id="robocasa-gr1"></a>RoboCasa-GR1 | [Tabletop](https://github.com/robocasa/robocasa-gr1-tabletop-tasks/tree/4840e671596f93ca03651524b9f72ffb1aadfeff) | [`robocasagr1/evaluate.py`](adapters/robocasagr1/evaluate.py) |
| <a id="bench2dex"></a>Bench2Dex | [Full](https://github.com/Bench2Dex/Bench2Dex) | [`bench2dex/bridge.py`](adapters/bench2dex/bridge.py) |

## Hand Adaptation

The pretrained model uses [9 wrist values and 20 finger angles per hand](../data/README.md#hand-representation). Each benchmark adapter maps its native state and commands to the policy.

| Benchmark | Adaptation |
| --- | --- |
| [RoboCasa-GR1](adapters/robocasagr1/wbik.py) | Predict wrist targets and finger commands. A [joint prior](adapters/robocasagr1/prior.py) predicts 14 arm and 3 waist joint offsets for each step. Use those postures to initialize bounded IK. |
| [HandsOn](adapters/handson/handson_ae/encoding.py) | Reorder the hands and convert wrist rotation vectors to 6D rotations, keeping all 20 finger channels per hand. |
| [Bench2Dex](adapters/bench2dex/geometry/codec.py) | Map robot joints to shared channels using each robot's joint order and signs. Apply task masks and restore fixed joints when decoding. |
| [DexJoCo-X](adapters/dexjocox/native.py) | Initialize separate state and action MLPs for each hand design from the pretrained layers. Map observed joints and commanded actuators separately when their counts differ. |
| [DexJoCo2](adapters/dexjoco2/codec.py) | Preserve the left and right 29-value blocks. Append `pinky_CMC` and `thumb_MCP_AA` for each hand in slots 58–61. Initialize them from slots 25, 10, 54 and 39 respectively, then train them independently. |

### Sharpa Wave with 22 Finger Channels

In DexJoCo-X, Sharpa Wave uses 22 finger channels per hand. Keep the 9 wrist values and initialize the two extra finger channels by copying pretrained MLP weights. The [slot mapping](adapters/dexjocox/slots.py) lists the source Wuji channel for each Sharpa channel, using zero-based indices.

```python
sharpa_wave = [0, 1, 2, 1, 3] + list(range(4, 16)) + [16, 16, 17, 18, 19]
```

Wuji channels `1` and `16` each initialize two Sharpa channels. [The adapter](adapters/dexjocox/native.py) copies the corresponding input columns, output rows and output biases. Each copy trains independently. The two hands together use `2 × (9 + 22) = 62` policy values.

## Training

Start from `weights/4b/model.safetensors`. Choose a `TASK` and place the dataset in the directory below.

| Benchmark | `TASK` | Data directory | Default steps |
| --- | --- | --- | ---: |
| HandsOn | [`handson`](../configs/handson.yaml) | `datasets/handson/` | 70,000 |
| DexJoCo-X | [`dexjoco-x`](../configs/dexjoco-x.yaml) | `datasets/dexjoco-x/` | 60,000 |
| [DexJoCo2](https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot) | [`dexjoco2`](../configs/dexjoco2.yaml) | `datasets/DexJoCo2-LeRobot/` | 60,000 |
| [RoboCasa-GR1](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim) | [`robocasa-gr1`](../configs/robocasa-gr1.yaml) | `datasets/PhysicalAI-Robotics-GR00T-Teleop-Sim/LeRobot/` | 50,000 |
| Bench2Dex | [`bench2dex`](../configs/bench2dex.yaml) | `datasets/bench2dex/` | 30,000 |

Run `--prepare` once, then launch training on [each node](../pretrain/README.md#training). Set `PAIDEX_GPUS_PER_NODE` and `PAIDEX_BATCH_SIZE` for your hardware.

```bash
TASK=handson
CFG="configs/$TASK.yaml"
python -m posttrain.launch --config "$CFG" --prepare
python -m posttrain.launch --config "$CFG" --dry-run
python -m posttrain.launch --config "$CFG"

if [ "$TASK" = robocasa-gr1 ]; then
  python -m posttrain.adapters.robocasagr1.train_prior --config "$CFG"
fi
```

The four-GPU runs used per-GPU batches of 64 for DexJoCo2 and 58 for RoboCasa-GR1. For [RoboCasa-GR1 evaluation](#robocasa-gr1), pass `--checkpoint runs/robocasa-gr1/combined` after training the joint prior.
