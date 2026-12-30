<p align="center">
  <a href="https://primotion-ai.github.io/Paidex/"><img src="docs/assets/figures/paidex-banner.svg" width="100%" alt="Paidex — Dense Interaction Caption is All You Need · Primotion"></a>
</p>

<p align="center">
  <a href="https://primotion-ai.github.io/Paidex/Paidex.pdf?v=0d6fe8fb4a20"><img src="docs/assets/figures/readme-paper.svg" alt="Paper"></a>
  <a href="https://primotion-ai.github.io/Paidex/"><img src="docs/assets/figures/readme-project.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/primotion-ai/Paidex"><img src="docs/assets/figures/readme-models.svg" alt="Hugging Face"></a>
  <a href="THIRD_PARTY.md"><img src="docs/assets/figures/readme-licenses.svg" alt="Licenses"></a>
  <a href="https://huggingface.co/primotion-ai/Paidex/tree/main/datasets/Paidex-Instruction-Following"><img src="docs/assets/figures/readme-dataset.svg" alt="Dataset"></a>
</p>

---

## 💡 About Paidex

**Paidex** is a family of vision-language-action models for dexterous manipulation. It learns from first-person videos of human demonstrations paired with hand trajectories.

**Dense interaction captions** describe the scene, what each hand is doing, and the goal of each action. Aligning these captions with motion helps Paidex distinguish different actions in the same scene and recognize similar skills across scenes.

## 📣 Updates

- [RoboCasa-GR1](posttrain/README.md#robocasa-gr1) is available with the [50k checkpoint](https://huggingface.co/primotion-ai/Paidex/tree/318df468ca0001867e51e976e7857894b58dc49e/weights/robocasa-gr1) and a learned joint prior for whole-body inverse kinematics.
- [DexJoCo2](posttrain/README.md#dexjoco2) is available with [training and inference code](posttrain/adapters/dexjoco2) and the [60k checkpoint](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/dexjoco2).
- [Real-robot post-training](posttrain/adapters/robot/README.md) now supports demonstration fine-tuning and Yuheng-guided reinforcement learning through the Paidex launcher.
- The [Hugging Face repository][hf] includes the code, all three base models, the RVQ tokenizer, and checkpoints for all five simulation benchmarks.

## 📋 To-Do List

- [x] Release the [pre-training code](pretrain/README.md)
- [x] Release the [post-training code](posttrain/README.md)
- [x] Release the [model weights](https://huggingface.co/primotion-ai/Paidex/tree/main/weights)
- [x] Release the [Paidex-Instruction Following dataset](https://huggingface.co/primotion-ai/Paidex/tree/main/datasets/Paidex-Instruction-Following) and [evaluation code](evaluation/README.md)
- [x] Release the [reinforcement learning (RL) code for real robots](posttrain/adapters/robot/README.md)

---

## Results

### 🏆 Simulation Benchmarks

We evaluate **Paidex** on five simulated dexterous manipulation benchmarks. HandsOn Core-50 tests task completion. DexJoCo-X measures success across seven hand designs. DexJoCo2 pairs Standard and Randomized episodes across 18 tasks. Bench2Dex reports both a composite score and a success rate. RoboCasa-GR1 tests tabletop manipulation with two dexterous hands and a movable waist.

| Benchmark | Metric | Paidex |
| :--- | :--- | ---: |
| HandsOn Core-50 | Success rate ↑ | **50.3%** |
| DexJoCo-X Training v1 | Mean success rate across seven hands ↑ | **70.67%** |
| [DexJoCo2 Full](posttrain/README.md#dexjoco2) (Sync, Vision) | Overall success rate ↑ | **45.52%** |
| [RoboCasa-GR1 Tabletop](posttrain/README.md#robocasa-gr1) | Mean success rate across 24 tasks ↑ | **86.17%** |
| Bench2Dex | Composite score ↑ | **72.32** |
| Bench2Dex (Full) | Success rate ↑ | **61.62%** |

In our evaluation on the public DexJoCo2 Full protocol, Paidex succeeded in **1,229 of 2,700** episodes. Success rates were **51.63%** on Standard and **39.41%** on Randomized.

On [RoboCasa-GR1 Tabletop](https://primotion-ai.github.io/Paidex/#results), a single Paidex checkpoint succeeded in **1,034 of 1,200** episodes (50 per task). Success rates were **80.33%** on the 6 articulated tasks and **88.11%** on the 18 rearrangement tasks.

Each benchmark uses a dedicated checkpoint and configuration with the same inference interface.

| Benchmark | Checkpoint | Evaluation Guide |
| :--- | :--- | :--- |
| HandsOn | [Paidex-HandsOn](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/handson) | [HandsOn](posttrain/README.md#handson) |
| DexJoCo-X | [Paidex-DexJoCo-X](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/dexjoco-x) | [DexJoCo-X](posttrain/README.md#dexjoco-x) |
| DexJoCo2 | [Paidex-DexJoCo2](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/dexjoco2) | [DexJoCo2](posttrain/README.md#dexjoco2) |
| RoboCasa-GR1 | [Paidex-RoboCasa-GR1](https://huggingface.co/primotion-ai/Paidex/tree/318df468ca0001867e51e976e7857894b58dc49e/weights/robocasa-gr1) | [RoboCasa-GR1](posttrain/README.md#robocasa-gr1) |
| Bench2Dex | [Paidex-Bench2Dex](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/bench2dex) | [Bench2Dex](posttrain/README.md#bench2dex) |

## 📊 Open-Loop Evaluation

**Paidex-Instruction Following** uses 1,000 observations from the [Apple EgoDex test split](https://github.com/apple-aiml-research/ml-egodex) and 2,000 paired instructions written for Paidex. Each pair changes either the acting hand or the target object while keeping the image and initial pose fixed.

| Dataset | Download | Evaluation Guide |
| :--- | :--- | :--- |
| Paidex-Instruction Following | [Hugging Face](https://huggingface.co/primotion-ai/Paidex/tree/main/datasets/Paidex-Instruction-Following) · [Download ZIP](https://huggingface.co/primotion-ai/Paidex/resolve/main/datasets/Paidex-Instruction-Following/Paidex-Instruction%20Following.zip) | [Run and score](evaluation/README.md) |

## 🚀 Getting Started

| Stage | What you can do | Guide |
| :--- | :--- | :--- |
| Data preparation | Filter demonstrations and pack 32-frame action windows. | [Hand representation](data/README.md#hand-representation) · [Filter and pack](data/README.md#filter-and-pack) |
| Video relabeling | Use Qwen3.8-27B to caption the scene and each hand, then align captions with actions. | [Relabel videos](data/README.md#qwen-annotation) · [Align captions](data/README.md#align-and-sample) |
| Action tokenization | Train or load the RVQ codebook for discrete actions. | [RVQ](pretrain/README.md#rvq) |
| Pre-training | Train the 2B, 4B, or 9B model with discrete action prediction and continuous flow matching. | [Add a dataset](pretrain/README.md#adding-a-dataset) · [Train](pretrain/README.md#training) · [Run inference](pretrain/README.md#inference) |
| Post-training | Fine-tune Paidex-4B for a benchmark by selecting its YAML config. | [Adapt a hand](posttrain/README.md#hand-adaptation) · [Fine-tune](posttrain/README.md#training) · [Evaluate](posttrain/README.md#evaluation-guide) |
| Real robots | Train on demonstrations, score successful rollouts with Yuheng, and refine the policy. | [Recordings](posttrain/adapters/robot/README.md#robot-recordings) · [SFT](posttrain/adapters/robot/README.md#demonstration-training) · [RL](posttrain/adapters/robot/README.md#policy-update) · [Inference](posttrain/adapters/robot/README.md#deployment) |

### Installation

Use Linux with Python 3.11, the CUDA Toolkit, and a C++ compiler. Run all commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

For inference with a Paidex checkpoint, download only the [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/main) configuration, tokenizer, processors and chat template. All five benchmarks use `4B`. For Paidex-2B or Paidex-9B, set `QWEN_SIZE` to `2B` or `9B`.

```bash
QWEN_SIZE=4B
hf download "Qwen/Qwen3.5-$QWEN_SIZE" \
  config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
  preprocessor_config.json video_preprocessor_config.json chat_template.jinja \
  --local-dir "models/Qwen3.5-$QWEN_SIZE"
```

### Checkpoints

| Model | Checkpoint | Guide |
| :--- | :--- | :--- |
| Paidex-2B | [`weights/2b/`](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/2b) | [Pre-training](pretrain/README.md#load-checkpoint) |
| Paidex-4B | [`weights/4b/`](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/4b) | [Pre-training](pretrain/README.md#load-checkpoint) |
| Paidex-9B | [`weights/9b/`](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/9b) | [Pre-training](pretrain/README.md#load-checkpoint) |
| Paidex-RVQ | [`weights/rvq/`](https://huggingface.co/primotion-ai/Paidex/tree/main/weights/rvq) | [Action tokenizer](pretrain/README.md#rvq) |

Place each `model.safetensors` in its model directory. Benchmark checkpoints go in `weights/handson/`, `weights/dexjoco-x/`, `weights/dexjoco2/`, `weights/bench2dex/`, and `weights/robocasa-gr1/`. Run `python tools/verify_weights.py weights --sha256` to verify the full set.

### Training Settings

Set `PAIDEX_NODES`, `PAIDEX_GPUS_PER_NODE`, and `PAIDEX_BATCH_SIZE` to control the number of nodes, GPUs per node, and batch size per process. Pre-training and RVQ training require `--max-steps N` or `PAIDEX_MAX_STEPS`. Post-training uses the [benchmark defaults](posttrain/README.md#training) unless overridden. The command-line option takes precedence.

## 📕 Citation

```bibtex
@techreport{liang2026paidex,
  title       = {{Paidex}: Dense Interaction Caption is All You Need},
  author      = {Liang, Shiyi and Meng, Xinpan and Lin, Tong and He, Haisen and Bai, Yifan and
                 Liu, Zihao and Lang, Siyi and Mao, Yiming and Kang, Zhijie and Zhang, Chi and
                 Huang, Chunsen and Zhang, Hanqi and Zhang, Gangcheng and Chang, Xinyuan and Ma, Zhiheng},
  institution = {Primotion},
  year        = {2026},
  url         = {https://primotion-ai.github.io/Paidex/}
}
```

## 📜 License

See [Third-party notices](THIRD_PARTY.md) for the licenses that apply to bundled components.

[hf]: https://huggingface.co/primotion-ai/Paidex
