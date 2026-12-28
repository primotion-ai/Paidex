# Real-robot post-training

[Method](METHOD.md) · [Recordings](#robot-recordings) · [SFT](#demonstration-training) · [Yuheng](#yuheng-scoring) · [RL](#policy-update) · [Deployment](#deployment) · [DexJoCo2 simulation](../../README.md#dexjoco2)

Paidex learns from demonstrations and then refines its policy using successful autonomous rollouts and expert interventions. The environment determines success. Yuheng assigns credit within each successful episode by comparing observations with reference keyframes. A single flow head learns from the selected segments. Deployment uses Paidex alone.

## Setup

Run commands from the Paidex repository root. Install the [Paidex environment](../../../README.md#installation) for recording conversion, training and inference. Place [Paidex-4B](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/4b) in `weights/4b/model.safetensors` and the Qwen3.5-4B configuration, tokenizer, image processor and chat template in `models/Qwen3.5-4B/`.

| Phase | Config | Initial checkpoint | Output | Updates |
|---|---|---|---|---:|
| Demonstration SFT | [robot-sft.yaml](../../../configs/robot-sft.yaml) | `weights/4b` | `runs/real-sft` | 5,000 |
| Progress-guided RL | [robot-rl.yaml](../../../configs/robot-rl.yaml) | `runs/real-sft` | `runs/real-rl` | 520 |

Both phases use the [shared launcher](../../launch.py). Set `PAIDEX_GPUS_PER_NODE` and `PAIDEX_BATCH_SIZE` for the number of local GPUs and examples per process. Use `--max-steps N` to override the update count. Each run writes a fresh output directory.

## Robot recordings

Create `datasets/real/episodes.json` following the [example manifest](episodes.example.json). Each record specifies the task, instruction, source, split and environment success flag. Start with the demo entries for SFT. Add autonomous and correction entries after collecting rollouts. A successful recording with $N$ executed commands contains $N+1$ observations, including the terminal observation.

| NPZ field | Shape | Contents |
|---|---|---|
| `state` | [N+1, 58] | Measured state at each observation |
| `action` | [N, 58] | Absolute targets sent to the controller at each executed step |
| `cam_high` | [N+1, H, W, 3] | Overhead RGB, uint8 |
| `cam_fisheye_left`, `cam_fisheye_right` | [N+1, H, W, 3] each | Wrist RGB, uint8 |

The Tianji dual-arm setup uses two Wuji Hand 2 units. [join_hands](pack.py) concatenates left and right targets. Each side contains the palm position in the calibrated camera frame (3 coordinates in meters), the first two rotation columns (6 coordinates) and 20 signed SDK joint angles in radians (thumb through little finger, S1–S4). [Codec](codec.py) encodes palm motion relative to the initial measured pose and finger targets as absolute angles. Training and deployment share the normalization statistics fitted on demonstrations.

- **demo** supplies SFT targets. For each reference demo, annotate 7–11 ordered keyframes as `[observation_index, progress]` pairs, from the initial observation at 0 to the successful final observation at 1.
- **auto** supplies autonomous segments. Assign a same-task reference ID. Start a segment every 8 control steps and score up to 24 steps ahead.
- **correction** supplies expert segments. Record each reviewed continuous intervention as `[start, stop, hand]` with an exclusive stop and `left`, `right` or `both`. Use separate intervals for action sequences separated by waiting or retries. For example, `[41,65,"right"]` produces two right-hand segments covering steps 41–56 and 49–64. Their endpoint observations are 57 and 65.

Run the packer once for each successful recording, using the corresponding manifest ID. Keep failed episodes in the manifest for the audit. The packer writes a directory for each packed ID containing `state.npy`, `action.npy` and `im448.npy`.

```bash
python -m posttrain.adapters.robot.pack --data datasets/real --id mug_demo_01 --input raw/mug_demo_01.npz
```

## Demonstration training

The SFT recipe fits normalization statistics on successful demonstrations and trains on full 32-step action windows. Use demonstrations with at least 32 executed commands.

```bash
python -m posttrain.launch --config configs/robot-sft.yaml --prepare
python -m posttrain.launch --config configs/robot-sft.yaml --probe
python -m posttrain.launch --config configs/robot-sft.yaml
```

`--prepare` builds the segment index and `--probe` checks one forward and backward pass. The [training engine](../../train.py) writes `metrics.jsonl` and exports `model.safetensors`, `normalization.json` and `robot.json` together. Use the [deployment interface](#deployment) with the SFT config to collect rollouts, then add their manifest entries and pack the successful recordings.

## Yuheng scoring

The [KeyframeScorer](yuheng_api.py) call accepts the instruction, K reference images, K progress values and B query images. It returns a B × K probability matrix. The [offline scorer](score.py) uses the overhead camera at each distinct segment endpoint. For an existing inference service, pass its callable directly to the scorer.

```python
from posttrain.adapters.robot.score import score

score(data_dir, scores_dir, scorer=keyframe_scorer, batch_size=1)
```

Run the scoring command from the Paidex root in a separate environment with the [Yuheng SDK](https://github.com/primotion-ai/Yuheng) installed. The SDK adapter uses [Yuheng-27B v1](https://huggingface.co/primotion-ai/Yuheng/tree/main/Yuheng-27B). It reads the scoring head probabilities and checks their expectation against the public progress output on the same forward pass.

```bash
python -m posttrain.adapters.robot.score --data datasets/real --output datasets/real/scores \
  --weights /path/to/Yuheng-27B --device cuda:0 --batch-size 1
```

## Policy update

Return to the Paidex environment. The [selector](progress.py) subtracts half a standard deviation from each progress estimate, then measures the change between the segment endpoints. It retains gains of at least 0.008 and assigns each retained segment a weight of `min(1.7, 1 + 4 * gain)`. The [single-head loss](flow.py) averages the weighted flow errors over uniformly sampled segments. The mask selects the recorded steps and the active hands.

```bash
python -m posttrain.launch --config configs/robot-rl.yaml --prepare
python -m posttrain.launch --config configs/robot-rl.yaml --probe
python -m posttrain.launch --config configs/robot-rl.yaml
```

Inspect `datasets/real/prepared-rl/windows.json` for the episode, start, end, hands, gain and weight of each selected segment. The accompanying `audit.json` reports counts and input digests. For another round, set `initial_checkpoint` to the previous policy directory, choose fresh `manifest_dir` and `output` paths, and point `inference.checkpoint` at the new output.

## Deployment

The [shared inference API](../../infer.py) consumes a measured 58D state, the three named HWC uint8 RGB images and an instruction. Each call returns 32 absolute targets. Read the first eight with `plan.command(i)`, then replan from a new observation and advance `query_index`.

```python
from posttrain.infer import Policy
from posttrain.adapters.robot.codec import split_target

policy = Policy("configs/robot-rl.yaml", device="cuda:0")
obs = {"state": state58, "images": rgb_by_name, "instruction": instruction}
plan = policy.predict(obs, episode_seed=42, query_index=0)
target = split_target(plan.command(0))
```

Each side of `target` contains `position_m`, `rotation` and `finger_rad`. The workstation handles inverse kinematics and execution. For a single observation, store `state` and the three camera arrays in `obs.npz` and the instruction in `obs.json` as `{"instruction": "Hang the mug on the hook."}`. The CLI saves the first 58D target in `command.npy`.

```bash
python -m posttrain.infer --config configs/robot-rl.yaml --input obs.npz \
  --metadata obs.json --output command.npy
```

## CPU checks

The [robot tests](../../../tests/test_robot.py) use synthetic observations, reference probabilities and a small Qwen policy.

```bash
python -m unittest discover -s tests -p 'test_robot.py' -v
```

Use the following check to validate the base checkpoint and compare the training and inference processor inputs on CPU.

```python
from posttrain.config import adapter, load_config

cfg = load_config("configs/robot-sft.yaml")
print(adapter(cfg).check(cfg))
```
