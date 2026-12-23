# Last Eye Standing

[![tests](https://github.com/fabiannabil1/last-eye-standing/actions/workflows/tests.yml/badge.svg)](https://github.com/fabiannabil1/last-eye-standing/actions/workflows/tests.yml)

<img src="docs/poster.jpg" width="480" alt="Poster: a giant green camera lens at the centre of a shattered world. Each shard shows the same castle through a different camera problem. A hooded ruler raises iron gauntlets below it">

**Eight ways to see. One survives.**

This is the computer vision edition of [Battleworld](https://github.com/fabiannabil1/battleworld). In the first edition, every world had different physics. Here, every world has a **different way of building a vision model**: its own architecture and its own training recipe. They fight on the same exam, and the losers are destroyed. What they leave behind is their DNA and their skills.

> **Work in progress.** The code and its tests are here, but there are no results yet. The `salvage` mode, which is the main idea, stalled in a trial run and still needs a fix. The other four modes completed a small trial.

## The fight

1. **Eight worlds.** Each starts with random DNA: convolution, residual, depthwise or attention blocks at each stage, plus width, depth, optimizer, learning rate and augmentation.
2. **Incursion.** Worlds collide in pairs. The one that recognises fewer photos is destroyed.
3. **Inheritance.** A child is built from both parents. Where their genes differ, the gene with the better record so far is favoured, and one gene mutates. The survivor and the child also learn from whichever parent handles each camera condition better.
4. **Battleworld.** After three generations, the best model left gets the final training, with each condition taught by the best model left for it.

Weights cannot be copied between different architectures, so skills are passed on by imitation: the student learns to match its teacher's answers.

## The exam

Ordinary photos of ten kinds of object, each damaged by one of eight camera problems: **night, fog, rain, glare, motion blur, low resolution, sensor noise or a dirty lens**. Final scores come from photos that are never used for training or for choosing survivors. Two extra tests use clean photos and photos with two problems at once.

## Who it has to beat

| Mode | What happens |
|---|---|
| `hand` | One hand-designed ResNet gets the whole budget |
| `random` | Random search tries as many designs, then trains the best one further |
| `destroy` | Losers vanish and are replaced by new random designs |
| `dna` | Losers pass on genes only |
| `salvage` | Losers pass on genes and skills |

Every mode processes the same number of images. If `salvage` cannot beat `random` and `hand`, the idea does not help here, and the results will say so.

## Run it

You need [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU. In speed tests on a 4 GB laptop card, training used about 1 GB of its memory.

```bash
uv sync --extra cuda
source .venv/bin/activate
pytest

# Imagenette, about 100 MB
mkdir -p data/imagenette/raw
curl -L -o data/imagenette/imagenette2-160.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz
tar xzf data/imagenette/imagenette2-160.tgz -C data/imagenette/raw

last-eye-standing --arms hand random destroy dna
```

Run these from the root of the repository. Finished runs are saved to `results.jsonl` and skipped next time.

## Project layout

```text
src/last_eye_standing/
  conditions.py   the eight camera problems
  train.py        DNA, architectures, training and collisions
tests/            conditions, architectures and inheritance
docs/             poster
```

## Credits

Photos come from [Imagenette](https://github.com/fastai/imagenette) by fast.ai and are not included here. The poster is original artwork, and its shards were made with the same camera conditions as the exam. This is an unofficial fan project, not affiliated with or endorsed by Marvel.
