# SIRCL for CODI and SIM-CoT

SIRCL adds a training loss to CODI and SIM-CoT. For each example, it computes
the centroid of the `T` generated latent states before projection. It averages
`max(0, distance - R)` across states and examples, using Euclidean distance to
the centroid. The training objective weights this penalty by `λ`.
[Loss implementation](CODI/src/trajectory_consistency.py)

This release includes training and evaluation launchers for the three paper
backbones.

## Setup

The GPU recipes use Python 3.10+ on Linux with CUDA and bfloat16 support.

```bash
git clone --single-branch --branch release/simcot-sircl https://github.com/whitesweater/baseline-simcon.git
cd baseline-simcon
python -m pip install -r CODI/requirements.txt
```

## Paper models

| Backbone | Training script | Evaluation script | Projection dim |
| --- | --- | --- | ---: |
| LLaMA-3.2-1B-Instruct | [train_llama1b.sh](CODI/scripts/train_llama1b.sh) | [eval_llama1b.sh](CODI/scripts/eval_llama1b.sh) | 2048 |
| LLaMA-3.2-3B-Instruct | [train_llama3b.sh](CODI/scripts/train_llama3b.sh) | [eval_llama3b.sh](CODI/scripts/eval_llama3b.sh) | 3072 |
| Qwen3-0.6B-Base | [train_qwen3_0p6b.sh](CODI/scripts/train_qwen3_0p6b.sh) | [eval_qwen3_0p6b.sh](CODI/scripts/eval_qwen3_0p6b.sh) | 1024 |

The launchers select the matching Hugging Face model ID and projection size.
To use a local copy of the base model, set `MODEL_PATH` to a directory whose
name contains `llama` or `qwen`.

## Train

Choose a model-specific training script and set `METHOD`.

| `METHOD` | Decoder supervision | SIRCL loss |
| --- | --- | --- |
| `codi` | Off | Off |
| `codi-sircl` | Off | On |
| `simcot` | On | Off |
| `simcot-sircl` (default) | On | On |

For GSM8K-Aug (`DATA_NAME=icot`, the training default), set `TRAIN_DATA` to a
local JSON array. Each record needs a `question`, an `answer` string ending in
the numeric answer, and either a `cot` string or a list of `steps` strings.
SIM-CoT reads reasoning steps marked with `<<...>>` for decoder supervision.

```json
[
  {
    "question": "A box holds 3 red balls and 2 blue balls. How many balls are in the box?",
    "cot": "There are <<3+2=5>> 5",
    "answer": "5"
  }
]
```

For CommonsenseQA training, set `DATA_NAME=commonsense` to load the
`train` split of `zen-E/CommonsenseQA-GPT4omini`.

Run the LLaMA-1B SIRCL variant on GSM8K-Aug with this command.

```bash
TRAIN_DATA=/path/to/gsm8k_aug_train.json \
METHOD=simcot-sircl OUTPUT_DIR=./outputs \
bash CODI/scripts/train_llama1b.sh
```

The model-specific launchers default to `NUM_LATENT=6` and `NPROC_PER_NODE=4`.
Set `NPROC_PER_NODE`, `BATCH_SIZE`, and `GRAD_ACC` for your GPU setup. Set
`SIRCL_RADIUS` and `SIRCL_WEIGHT` to override the regularization defaults.

### GSM8K-Aug launcher defaults

| Backbone and method | Learning rate | Batch per device | Epochs | SIRCL radius | SIRCL weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| LLaMA-3.2-1B-Instruct, with SIRCL | `8e-4` | 32 | 10 | 2 | 0.1 |
| LLaMA-3.2-3B-Instruct, with SIRCL | `3e-4` | 16 | 10 | 2 | 0.1 |
| Qwen3-0.6B-Base, SIM-CoT | `3e-4` | 96 | 10 | — | — |
| Qwen3-0.6B-Base, SIM-CoT + SIRCL | `3e-4` | 96 | 20 | 6 | 0.05 |

The Qwen3 script sets `WARMUP_RATIO=0.05` and `MAX_GRAD_NORM=1.0`.

By default, training saves a checkpoint after each epoch under
`OUTPUT_DIR` (`./outputs`). The run directory follows this layout.

```text
<OUTPUT_DIR>/<EXPT_NAME>/<model>/ep_<epochs>/lr_<learning-rate>/seed_<seed>/checkpoint-<step>/
```

`EXPT_NAME` defaults to `<DATA_NAME>-<METHOD>` and `SEED` defaults to `11`.

## Evaluate

Use the evaluation script for the same backbone and set `CKPT_DIR` to the
trained checkpoint directory. If you overrode `MODEL_PATH` or `PROJECTION_DIM`
during training, pass the same values here. Set `NUM_LATENT` to the desired
evaluation budget.

For GSM8K (the evaluation default), GSM-Hard, SVAMP, or ASDiv, set `DATA_NAME`
to `gsm8k`, `gsm-hard`, `svamp`, or `asdiv` and provide a local JSON array
with `question` and `answer` fields in `EVAL_DATA`. For
`DATA_NAME=commonsense`, the evaluator uses the `validation` split of
`zen-E/CommonsenseQA-GPT4omini` by default and accepts an optional local
`EVAL_DATA` file.

```bash
CKPT_DIR=/path/to/checkpoint-1000 \
DATA_NAME=gsm8k EVAL_DATA=/path/to/gsm8k_test.json \
EVAL_OUTPUT_DIR=./outputs/eval/checkpoint-1000 \
bash CODI/scripts/eval_llama1b.sh
```

The evaluator prints accuracy and writes predictions to
`EVAL_OUTPUT_DIR/<dataset>.json`.

## Attribution and license

This release builds on the original SIM-CoT implementation.
[Upstream SIM-CoT repository](https://github.com/InternLM/SIM-CoT)

```bibtex
@article{wei2025simcot,
  title={{SIM-COT}: Supervised Implicit Chain-of-Thought},
  author={Wei, Xilin and Liu, Xiaoran and Zang, Yuhang and Dong, Xiaoyi and Cao, Yuhang and Wang, Jiaqi and Qiu, Xipeng and Lin, Dahua},
  journal={arXiv preprint arXiv:2509.20317},
  year={2025}
}
```

The upstream implementation builds on CODI and Coconut.
[CODI](https://github.com/zhenyi4/codi) ·
[Coconut](https://github.com/facebookresearch/coconut)

See the Apache 2.0 license for distribution terms. [LICENSE](LICENSE)
