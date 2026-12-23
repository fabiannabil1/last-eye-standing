"""Eight ways to build a vision model fight it out. Losers die, but their skills and DNA can live on.

Every arm processes the same number of images. Collision tests, distillation and
training the ones that die are all paid from that budget.
"""
import argparse, copy, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from .conditions import NAMES, apply

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ALL, SIZE, BS = tuple(range(8)), 96, 128
GENERATIONS, FINAL = 3, 0.35  # share of the budget kept for the last survivor
MAX_MACS = 320e6
DATA, MODELS = Path("data/imagenette"), Path("models")
USED = 0  # images processed by the current run

GENES = {
    "stage1": ["plain", "residual", "depthwise", "attention"],
    "stage2": ["plain", "residual", "depthwise", "attention"],
    "stage3": ["plain", "residual", "depthwise", "attention"],
    "width": [32, 48, 64],
    "depth": [1, 2],
    "stem": ["overlap", "patch"],
    "act": ["relu", "gelu"],
    "optimizer": ["sgd", "adamw"],
    "lr": [0.5, 1.0, 2.0],
    "augment": ["flip", "cutout", "mixup"],
    "smoothing": [0.0, 0.1],
}
HAND = dict(stage1="residual", stage2="residual", stage3="residual", width=48, depth=1, stem="overlap", act="relu",
            optimizer="sgd", lr=1.0, augment="flip", smoothing=0.1)
ARMS = {
    "hand": "one hand-designed ResNet gets the whole budget",
    "random": "random search: as many random designs as evolution tries, best one gets the final training",
    "destroy": "losers vanish, replaced by new random designs",
    "dna": "losers pass on genes",
    "salvage": "losers pass on genes and skills",
}


# ---------------------------------------------------------------- data

def load(root=DATA):
    """Imagenette as uint8 tensors. The last tenth of each training class is kept for collisions."""
    cache = root / "imagenette112.npz"
    if not cache.exists():
        from PIL import Image
        arr = {}
        for split in ("train", "val"):
            xs, ys = [], []
            for y, d in enumerate(sorted(p for p in (root / "raw/imagenette2-160" / split).iterdir() if p.is_dir())):
                for f in sorted(d.glob("*.JPEG")):
                    im = Image.open(f).convert("RGB")
                    k = 112 / min(im.size)
                    im = im.resize((max(112, round(im.width * k)), max(112, round(im.height * k))), Image.BILINEAR)
                    l, t = (im.width - 112) // 2, (im.height - 112) // 2
                    xs.append(np.asarray(im.crop((l, t, l + 112, t + 112)))); ys.append(y)
            arr[split + "_x"], arr[split + "_y"] = np.stack(xs), np.array(ys)
        np.savez(cache, **arr)
    z = np.load(cache)
    t = {k: torch.from_numpy(z[k]) for k in z.files}
    y = t["train_y"]
    assert y.unique().tolist() == list(range(10)), "expected ten classes"
    held = torch.cat([(y == c).nonzero().squeeze(1)[-(int((y == c).sum()) // 10):] for c in range(10)])
    keep = torch.ones(len(y), dtype=torch.bool); keep[held] = False
    chw = lambda x: x.permute(0, 3, 1, 2).contiguous().to(DEV)
    return dict(train=(chw(t["train_x"][keep]), y[keep].to(DEV)), pick=(chw(t["train_x"][held]), y[held].to(DEV)),
                test=(chw(t["val_x"]), t["val_y"].to(DEV)))


# ---------------------------------------------------------------- DNA -> model

class Conv(nn.Module):
    """plain: two 3x3 convolutions. residual: the same with a skip. depthwise: large separable kernel with a skip."""

    def __init__(self, w, kind, act):
        super().__init__()
        self.skip = kind != "plain"
        if kind == "depthwise":
            self.f = nn.Sequential(nn.Conv2d(w, w, 7, 1, 3, groups=w, bias=False), nn.BatchNorm2d(w),
                                   nn.Conv2d(w, 4 * w, 1), act(), nn.Conv2d(4 * w, w, 1, bias=False), nn.BatchNorm2d(w))
        else:
            self.f = nn.Sequential(nn.Conv2d(w, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), act(),
                                   nn.Conv2d(w, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w))
            self.out = act()

    def forward(self, x):
        y = self.f(x) + x if self.skip else self.f(x)
        return self.out(y) if hasattr(self, "out") else y


class Attention(nn.Module):
    """Every patch looks at every other patch."""

    def __init__(self, w, act):
        super().__init__()
        self.where = nn.Conv2d(w, w, 3, 1, 1, groups=w)  # position information
        self.n1, self.n2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.proj, self.heads = nn.Linear(w, 3 * w), nn.Linear(w, w), w // 16
        self.mlp = nn.Sequential(nn.Linear(w, 3 * w), act(), nn.Linear(3 * w, w))

    def forward(self, x):
        x = x + self.where(x)
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        q, k, v = self.qkv(self.n1(t)).reshape(b, h * w, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        t = t + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, h * w, c))
        t = t + self.mlp(self.n2(t))
        return t.transpose(1, 2).reshape(b, c, h, w)


class Net(nn.Module):
    def __init__(self, dna):
        super().__init__()
        act, w = {"relu": nn.ReLU, "gelu": nn.GELU}[dna["act"]], dna["width"]
        if dna["stem"] == "patch":
            layers = [nn.Conv2d(3, w, 4, 4, bias=False), nn.BatchNorm2d(w)]
        else:
            layers = [nn.Conv2d(3, w // 2, 3, 2, 1, bias=False), nn.BatchNorm2d(w // 2), act(),
                      nn.Conv2d(w // 2, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), act()]
        for i in range(3):
            if i:
                layers += [nn.Conv2d(w, 2 * w, 2, 2, bias=False), nn.BatchNorm2d(2 * w)]
                w *= 2
            kind = dna[f"stage{i + 1}"]
            layers += [Attention(w, act) if kind == "attention" else Conv(w, kind, act) for _ in range(dna["depth"])]
        self.body, self.head = nn.Sequential(*layers), nn.Linear(w, 10)

    def forward(self, x):
        return self.head(self.body((x - 0.45) / 0.25).mean((2, 3)))


def macs(dna):
    counter = FlopCounterMode(display=False)
    with torch.device("meta"), counter:
        Net(dna).eval()(torch.empty(1, 3, SIZE, SIZE))
    return counter.get_total_flops() / 2


def random_dna(rng):
    while True:
        dna = {k: rng.choice(v) for k, v in GENES.items()}
        if macs(dna) <= MAX_MACS:
            return dna


def cross(win, lose, seen, rng):
    """Child of both parents. Where they differ, the gene with the better record so far is favoured. One gene mutates."""
    def record(k, v):
        s = [score for dna, score in seen if dna[k] == v]
        return sum(s) / len(s)

    while True:
        child = {}
        for k in GENES:
            a, b = win[k], lose[k]
            child[k] = a if record(k, a) >= record(k, b) else b
            if rng.random() < 0.2:
                child[k] = rng.choice([a, b])
        k = rng.choice(list(GENES))
        child[k] = rng.choice([v for v in GENES[k] if v != child[k]])
        if macs(child) <= MAX_MACS and all(child != d for d, _ in seen):
            return child


# ---------------------------------------------------------------- training

class World:
    def __init__(self, dna):
        self.dna, self.net = dna, Net(dna).to(DEV, memory_format=torch.channels_last)


def forward(net, x):
    with torch.autocast(DEV, torch.bfloat16):
        return net(x.contiguous(memory_format=torch.channels_last)).float()


def batch(data, augment, g):
    """Random photos, each seen under a random camera condition. Returns soft class targets."""
    x, y = data
    i = torch.randint(len(y), (BS,), device=DEV, generator=g)
    dy, dx = torch.randint(112 - SIZE + 1, (2,), device=DEV, generator=g).tolist()
    im = x[i, :, dy:dy + SIZE, dx:dx + SIZE].float() / 255
    flip = torch.rand(BS, device=DEV, generator=g) < 0.5
    im[flip] = im[flip].flip(3)
    law = torch.randint(8, (BS,), device=DEV, generator=g)
    im, target = apply(im, law, g), F.one_hot(y[i], 10).float()
    if augment == "cutout":
        a, b = torch.randint(SIZE - 32, (2,), device=DEV, generator=g).tolist()
        im[:, :, a:a + 32, b:b + 32] = 0.45
    elif augment == "mixup":
        lam = 0.7 + 0.3 * torch.rand(1, device=DEV, generator=g)
        im, target = lam * im + (1 - lam) * im.flip(0), lam * target + (1 - lam) * target.flip(0)
    return im, target, law


def learn(world, data, images, g, teachers=None):
    """Train for a number of images. `teachers[c]` is the network that teaches camera condition c."""
    global USED
    dna, net = world.dna, world.net
    steps = max(0, round(images / BS))
    sgd = dna["optimizer"] == "sgd"
    top = (0.1 if sgd else 0.002) * dna["lr"]
    opt = (torch.optim.SGD(net.parameters(), top, 0.9, weight_decay=5e-4, nesterov=True) if sgd
           else torch.optim.AdamW(net.parameters(), top, weight_decay=0.05))
    net.train()
    for k in range(steps):
        p = k / steps
        for gr in opt.param_groups:
            gr["lr"] = top * (p / 0.1 if p < 0.1 else 0.5 * (1 + np.cos(np.pi * (p - 0.1) / 0.9)))
        x, target, law = batch(data, dna["augment"], g)
        USED += BS
        out = forward(net, x)
        loss = F.cross_entropy(out, target, label_smoothing=dna["smoothing"])
        if teachers:
            soft = torch.empty(BS, 10, device=DEV)
            with torch.no_grad():
                for t in set(teachers):
                    m = torch.tensor([u is t for u in teachers], device=DEV)[law]
                    if m.any():
                        soft[m] = forward(t, x[m])
            loss = 0.5 * loss + 0.5 * 4 * F.kl_div(F.log_softmax(out / 2, 1), F.softmax(soft / 2, 1), reduction="batchmean")
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()


@torch.no_grad()
def exam(net, data, seed, laws=ALL, stacked=False, charge=False):
    """Accuracy under each condition. Same photos and same damage for everyone with the same seed."""
    global USED
    x, y = data
    g = torch.Generator(DEV).manual_seed(seed)
    order, o = torch.randperm(len(y), device=DEV, generator=g), (112 - SIZE) // 2
    table = torch.tensor(laws, device=DEV)
    hits, count = torch.zeros(9, device=DEV), torch.zeros(9, device=DEV)
    net.eval()
    for i in order.split(256):
        im = x[i, :, o:o + SIZE, o:o + SIZE].float() / 255
        law = table[torch.randint(len(laws), (len(i),), device=DEV, generator=g)]
        im = apply(im, law, g)
        if stacked:  # a second, different condition on top: never seen in training
            im = apply(im, (law + torch.randint(1, 8, (len(i),), device=DEV, generator=g)) % 8, g)
        ok = (forward(net, im).argmax(1) == y[i]).float()
        hits.index_add_(0, law % 9, ok); count.index_add_(0, law % 9, torch.ones_like(ok))
    USED += len(order) * charge
    return (hits.sum() / count.sum()).item(), (hits / count.clamp(min=1))[:8].tolist()


def run(arm, seed, total, data):
    global USED
    USED, t0 = 0, time.time()
    torch.manual_seed(seed)
    g, rng = torch.Generator(DEV).manual_seed(seed), random.Random(seed)
    train, pick = data["train"], data["pick"]
    seen, log = [], []
    tries = 8 + 4 * GENERATIONS
    # evolution: 8 first trainings, then per generation 4 survivors (half a share) and 4 newcomers (a full share)
    share = total * (1 - FINAL) / (8 + 6 * GENERATIONS)

    def judge(w, gen):
        w.score, w.per = exam(w.net, pick, seed * 100 + gen, charge=True)
        return w

    if arm == "hand":
        champion, teachers = World(HAND), None
    elif arm == "random":
        champion = None
        for _ in range(tries):
            w = World(random_dna(rng))
            learn(w, train, total * (1 - FINAL) / tries - len(pick[1]), g)
            judge(w, 0); seen.append((w.dna, w.score))
            champion = w if champion is None or w.score > champion.score else champion
        teachers = None
    else:
        worlds = [World(random_dna(rng)) for _ in range(8)]
        for w in worlds:
            learn(w, train, share - len(pick[1]), g)
            judge(w, 0); seen.append((w.dna, w.score))
        for gen in range(1, GENERATIONS + 1):
            rng.shuffle(worlds)
            nxt = []
            for a, b in zip(worlds[::2], worlds[1::2]):
                win, lose = (a, b) if a.score >= b.score else (b, a)
                child = World(random_dna(rng) if arm == "destroy" else cross(win.dna, lose.dna, seen, rng))
                teachers = None
                if arm == "salvage":  # each camera condition is taught by the parent that handles it better
                    old = copy.deepcopy(win.net).eval()
                    lose.net.eval()
                    teachers = [old if p >= q else lose.net for p, q in zip(win.per, lose.per)]
                learn(win, train, share / 2 - len(pick[1]), g, teachers)
                learn(child, train, share - len(pick[1]), g, teachers)
                judge(win, gen); judge(child, gen); seen.append((child.dna, child.score))
                log.append(dict(generation=gen, survivor=win.dna, destroyed=lose.dna, child=child.dna,
                                survivor_score=win.score, child_score=child.score))
                nxt += [win, child]
            worlds = nxt
        worlds.sort(key=lambda w: -w.score)
        champion, teachers = worlds[0], None
        if arm == "salvage":  # Battleworld: every condition is taught by the best world left for it
            old = copy.deepcopy(champion.net).eval()
            nets = [old] + [w.net.eval() for w in worlds[1:]]
            teachers = [nets[max(range(8), key=lambda j: worlds[j].per[c])] for c in range(8)]
    learn(champion, train, total - USED, g, teachers)
    test = data["test"]
    final, per = exam(champion.net, test, 99)
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(dna=champion.dna, net=champion.net.state_dict()), MODELS / f"{arm}-{seed}-{total:.0f}.pt")
    return dict(arm=arm, seed=seed, total=total, images=USED, final=final, per_condition=dict(zip(NAMES, per)),
                clean=exam(champion.net, test, 99, laws=(-1,))[0], stacked=exam(champion.net, test, 99, stacked=True)[0],
                dna=champion.dna, macs=macs(champion.dna), tried=seen, log=log, seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=float, default=1.2e6, help="images processed per run")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--out", default="results.jsonl", help="finished runs are appended here and skipped next time")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    out, data = Path(a.out), load()
    res = [json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
    done = {(r["arm"], r["seed"]) for r in res if r["total"] == a.images}
    for seed in range(a.seeds):
        for arm in a.arms:
            if (arm, seed) in done:
                continue
            r = run(arm, seed, a.images, data)
            with out.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"{arm:8} seed {seed}  exam {r['final']:.1%}  worst {min(r['per_condition'].values()):.1%}  clean {r['clean']:.1%}  "
                  f"stacked {r['stacked']:.1%}  {r['images']:.0f} images  {r['macs'] / 1e6:.0f}M MACs  {r['seconds']:.0f}s  "
                  + " ".join(str(v) for v in r["dna"].values()), flush=True)


if __name__ == "__main__":
    main()
