import random
import pytest
import torch
from last_eye_standing.conditions import NAMES, apply
from last_eye_standing.train import GENES, HAND, MAX_MACS, Net, cross, macs, random_dna


def test_every_condition_changes_the_image_and_stays_in_range():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(6, 3, 96, 96) * 0.6 + 0.2
    for k in range(len(NAMES)):
        y = apply(x, torch.full((6,), k), g)
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1 and y.isfinite().all()
        assert (y - x).abs().mean() > 0.01, NAMES[k]


def test_clean_images_are_untouched_and_conditions_are_per_image():
    x = torch.rand(4, 3, 96, 96)
    y = apply(x, torch.tensor([-1, 0, -1, 5]), torch.Generator().manual_seed(0))
    assert torch.equal(y[0], x[0]) and torch.equal(y[2], x[2]) and not torch.equal(y[1], x[1])


@pytest.mark.parametrize("gene,value", [(k, v) for k in ("stage1", "stage2", "stage3", "width", "depth", "stem", "act") for v in GENES[k]])
def test_every_architecture_gene_builds(gene, value):
    assert Net(HAND | {gene: value})(torch.rand(2, 3, 96, 96)).shape == (2, 10)


def test_child_is_new_within_budget_and_mostly_made_of_its_parents():
    rng = random.Random(0)
    for _ in range(10):
        a, b = random_dna(rng), random_dna(rng)
        c = cross(a, b, [(a, 0.6), (b, 0.5)], rng)
        assert c not in (a, b) and macs(c) <= MAX_MACS
        assert sum(c[k] not in (a[k], b[k]) for k in GENES) <= 1
