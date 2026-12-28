# Paidex Post-Training

[Paidex](../README.md) · [Checkpoints](README.md#load-checkpoint) · [Evaluation](README.md#evaluation-guide) · [Hand Adaptation](#hand-adaptation) · [Training](README.md#training) · [Real robots](#real-robot-post-training)

The four benchmarks and the real-robot recipes share `posttrain.launch` and `posttrain.infer`. Run the commands from the repository root in the [main environment](../README.md#installation).

## Real-robot post-training

Follow the [robot guide](adapters/robot/README.md) to pack demonstrations, collect rollouts, and score successful action segments. The [SFT recipe](../configs/robot-sft.yaml) starts from Paidex-4B. The [RL recipe](../configs/robot-rl.yaml) loads the SFT checkpoint and weights the flow loss by local progress. Use the dry run to inspect each training command.

```bash
python -m posttrain.launch --config configs/robot-sft.yaml --dry-run
python -m posttrain.launch --config configs/robot-rl.yaml --dry-run
```

Use the [robot inference example](adapters/robot/README.md#deployment) to obtain absolute palm poses and finger targets from either checkpoint.

## Load Checkpoint

| Benchmark | Checkpoint | `TASK` |
| --- | --- | --- |
| HandsOn | [Paidex-HandsOn](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/handson) | `handson` |
| DexJoCo-X | [Paidex-DexJoCo-X](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/dexjoco-x) | `dexjoco-x` |
| DexJoCo2 | [Paidex-DexJoCo2](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/dexjoco2) | `dexjoco2` |
| Bench2Dex | [Paidex-Bench2Dex](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/bench2dex) | `bench2dex` |

Download `model.safetensors` from the checkpoint link above and save it in `weights/$TASK/`. For DexJoCo2, also download `normalization.json` to the same folder. Set `TASK` in the example below to match your benchmark.

Put the Qwen3.5-4B configuration, tokenizer, image processor, and chat template in `models/Qwen3.5-4B/`.

```bash
TASK=handson
CFG="configs/$TASK.yaml"
python -m posttrain.infer --config "$CFG" --checkpoint "weights/$TASK" --device cuda --check
```

## Evaluation Guide

Set `TASK` in the [load command](README.md#load-checkpoint) and use the same shell for inference. Save the state under `state` and each RGB image under its camera name in `observation.npz`. Put the remaining fields in `observation.json`.

### HandsOn

Use `TASK=handson` with [handson.yaml](../configs/handson.yaml). Supply a 52-element state, RGB images named `front`, `wrist_left`, and `wrist_right`, and an `instruction` in JSON. The policy returns a 52-element command. [Run inference](README.md#run-inference)

### DexJoCo-X

Use `TASK=dexjoco-x` with [dexjoco-x.yaml](../configs/dexjoco-x.yaml). Supply a `(2, 31)` state in right–left order and 256 × 256 RGB images named `front` and `wrist_right`. Add `wrist_left` for bimanual tasks.

Set `hand`, `task_id`, and the scene’s `contract` object in JSON. The policy returns a `(2, 28)` command. [Run inference](README.md#run-inference)

### DexJoCo2

The [60k policy](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/dexjoco2) uses [dexjoco2.yaml](../configs/dexjoco2.yaml) and the [DexJoCo2 adapter](adapters/dexjoco2/bridge.py). We ran the Full synchronous Vision protocol on 18 tasks and three seeds.

| Split | Successes / episodes | Success rate |
| --- | ---: | ---: |
| Overall | 1,229 / 2,700 | **45.52%** |
| Standard | 697 / 1,350 | **51.63%** |
| Randomized | 532 / 1,350 | **39.41%** |

**Load the policy.** Set up the Qwen3.5-4B processor files as described [above](#load-checkpoint). Run these commands from the Paidex root with the Paidex environment active. The download includes both the model and its normalization statistics.

```bash
TASK=dexjoco2
CFG="configs/$TASK.yaml"
hf download primotion-ai/Paidex --include 'weights/dexjoco2/*' --local-dir .
python -m posttrain.infer --config "$CFG" --device cuda --check
export PAIDEX="$PWD" POLICY_PYTHON="$(command -v python)"
```

**Run the simulator.** Follow the [official installation and asset instructions](https://github.com/brave-eai/dexjoco/blob/main/dexjoco2/docs/leaderboard.md). In the same shell, activate the simulator environment and enter the official `dexjoco2/` directory. The [policy script](adapters/dexjoco2/policy.py) runs in the Paidex environment. Use `--trusted-local` only for code you trust. The first command tests synthetic observations. The second launches the full evaluation.

```bash
args=(--mode sync --policy-script "$PAIDEX/posttrain/adapters/dexjoco2/policy.py"
      --policy-python "$POLICY_PYTHON" --policy-device cuda:0 --trusted-local)
dexjoco2-leaderboard check-policy "${args[@]}"
dexjoco2-leaderboard evaluate "${args[@]}" --full --sim-devices cuda:0 \
  --model-name Paidex --model-version DexJoCo2-60k --method-type vla \
  --external-data "Paidex 4B pretraining" --output outputs/paidex-dexjoco2-full
```

**Use a single observation.** For the [common inference command](#run-inference), supply `task_id` and `instruction` in JSON. Store the flat `state` and RGB arrays in the NPZ file. A right-hand state has 31 values. A bimanual state has 62, right hand first. Each hand has 22 finger angles, wrist XYZ in the midpoint frame and the first two rotation columns. Commands use the same absolute coordinates.

Use `front` (SDK `ego`) and `wrist_right`, plus `wrist_left` for bimanual tasks. Cabinet retrieval uses only `front`. The adapter fills unused views with black images. The SDK supplies no live camera extrinsics, so the policy uses the instruction to select a nominal training camera transform for both conditions. It predicts 32 steps with 10 flow steps and executes 16 commands before replanning.

### Bench2Dex

Use `TASK=bench2dex` with [bench2dex.yaml](../configs/bench2dex.yaml). Supply joint positions and RGB images named `cam_stereo_left`, `cam_wrist_left`, and `cam_wrist_right`. Set `task_id` and `instruction` in JSON. Optional fields are `names` and `robot`. [Run inference](README.md#run-inference)

### Run Inference

Run one observation through the policy and save the first command in the benchmark's native format.

```bash
python -m posttrain.infer --config "$CFG" \
  --input observation.npz --metadata observation.json --output command.npy
```

For simulator integration, combine the JSON fields with `state` and an `images` dictionary in `obs`. Pass the latest state to `plan.command` at each time step.

Request a new plan after `plan.length` commands and increment `query_index`. Reset it to zero at the start of each episode.

```python
from posttrain.infer import Policy

policy = Policy("configs/handson.yaml", device="cuda")
plan = policy.predict(obs, episode_seed=seed, query_index=0)
command = plan.command(0, obs["state"])
```

## Hand Adaptation

The pretrained model uses [9 wrist values and 20 finger angles per hand](../data/README.md#hand-representation). Each benchmark adapter maps its native state and commands to the policy.

| Benchmark | Adaptation |
| --- | --- |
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

Training starts from `weights/4b/model.safetensors`. Place the dataset in the directory specified by `data.data_root`. Run `--prepare` once, then launch training on [each node](../pretrain/README.md#training).
The default number of updates is 30,000 for Bench2Dex, 70,000 for HandsOn, and 60,000 for both DexJoCo-X and DexJoCo2. Override it with `--max-steps N` or `PAIDEX_MAX_STEPS`.

```bash
python -m posttrain.launch --config "$CFG" --prepare
python -m posttrain.launch --config "$CFG"
```

### Train on DexJoCo2

Place the 18 task folders from [DexJoCo2-LeRobot](https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot) directly under `datasets/DexJoCo2-LeRobot/`. Preserve each task's `meta/`, `provenance/`, `data/` and `videos/` directories. Preparation uses 1,800 demonstrations and writes the index and normalization statistics to `datasets/cache/dexjoco2/`. Training samples the paired renderings when available.

The 60k run used Paidex-4B, four GPUs, 64 windows per GPU (256 per update), 3,000 warmup updates and a peak learning rate of 2e-5. To reproduce the settings, run the following from the Paidex root.

```bash
CFG=configs/dexjoco2.yaml
export PAIDEX_NODES=1 PAIDEX_GPUS_PER_NODE=4 PAIDEX_BATCH_SIZE=64
export PAIDEX_WARMUP_STEPS=3000 PAIDEX_SAVE_EVERY=5000
python -m posttrain.launch --config "$CFG" --prepare
python -m posttrain.launch --config "$CFG" --dry-run
python -m posttrain.launch --config "$CFG"
```
