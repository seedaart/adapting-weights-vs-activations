"""Gated steering on original/shuffled pairs with optional Jensen-Shannon consistency."""
import math
import argparse
import json
import logging
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch import nn
import torch.nn.functional as F

DATA_DIR = Path(__file__).resolve().parent / "data"
if not (DATA_DIR / "train_augment.pt").is_file() and (DATA_DIR.parent.parent / "data/train_augment.pt").is_file():
    DATA_DIR = DATA_DIR.parent.parent / "data"
MODEL = MODEL_ID = "meta-llama/Llama-3.2-1B"
HF_TOKEN = ""  # Optional local Hugging Face token
SEED = 42
LETTERS = "ABCD"
log = logging.getLogger("steering")


def load_split(filename):
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing. Run medmcqa.ipynb first.')
    data = torch.load(path, map_location='cpu', weights_only=True)
    n = len(data['ids'])
    assert n and len(set(data['ids'])) == n, f'Expected unique IDs in {filename}'
    assert all(len(data[key]) == n for key in ('questions', 'options', 'subjects'))
    assert data['labels'].shape == (n,)
    assert torch.isin(data['labels'], torch.arange(4)).all()
    assert all(len(options) == 4 for options in data['options'])
    assert data['model'] == MODEL_ID and data['source'] == 'openlifescienceai/medmcqa'
    return data


def prompt(question, options):
    lines = [f'{letter}. {option}' for letter, option in zip(LETTERS, options)]
    return '\n'.join([f'Question: {question}', *lines, 'Answer:'])


def continuation_ids(text):
    prefix = tokenizer.encode(text)
    ids = []
    for letter in LETTERS:
        full = tokenizer.encode(text + ' ' + letter)
        assert full[:-1] == prefix, f'Expected one continuation token for {letter}'
        ids.append(full[-1])
    assert len(set(ids)) == 4
    return ids


class Steering(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.v = nn.Parameter(torch.randn(width) * 0.01)
        # Start each token gate at 0.5, with a nonzero gradient through sigmoid.
        self.gate_weight = nn.Parameter(torch.zeros(depth, width))
        self.gate_bias = nn.Parameter(torch.zeros(depth))
        self.raw = nn.Parameter(torch.zeros(()))
        self.bounds = nn.Parameter(torch.tensor([0., float(depth)]))
        self.register_buffer('layers', torch.arange(depth, dtype=torch.float32))

    def forward(self, k, strength=None):
        b, e = self.bounds
        gates = torch.sigmoid(k*(self.layers-b)) * torch.sigmoid(k*(e-self.layers))
        a = F.softplus(self.raw) if strength is None else strength
        shifts = (a * gates[:, None]) * F.normalize(self.v, dim=0)
        return shifts, self.gate_weight, self.gate_bias

@contextmanager
def inject(blocks, shifts):
    def hook(delta, weight, bias):
        def add(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            # Score each token using the block output before this intervention.
            score = F.linear(h, weight[None].to(h.dtype)).float() + bias
            gate = torch.sigmoid(score).to(h.dtype)
            shifted = h + gate * delta.to(h.dtype)
            return (shifted, *output[1:]) if isinstance(output, tuple) else shifted
        return add

    handles = []
    try:
        if shifts is not None:
            deltas, weights, biases = shifts
            assert len(blocks) == len(deltas) == len(weights) == len(biases)
            for block, delta, weight, bias in zip(blocks, deltas, weights, biases):
                handles.append(block.register_forward_hook(hook(delta, weight, bias)))
        yield
    finally:
        for handle in handles:
            handle.remove()

def logits(inputs, shifts=None):
    # Project only the last real token to avoid a batch × length × vocabulary tensor.
    with inject(model.model.layers, shifts):
        h = model.model(**inputs, use_cache=False).last_hidden_state
    last = inputs['attention_mask'].sum(1) - 1
    return model.lm_head(h[torch.arange(len(last), device=h.device), last]).float()

def batches(d, order):
    for idx in order.split(BATCH):
        texts = [prompt(d['questions'][i], d['options'][i]) for i in idx.tolist()]
        inputs = tok(texts, padding=True, return_tensors='pt').to(device)
        yield inputs, d['labels'][idx].to(device)

@torch.no_grad()
def evaluate(d, indices, shifts):
    preds = []
    for x, y in batches(d, torch.as_tensor(indices)):
        preds.append(logits(x, shifts)[:, answers].argmax(1).cpu())
    pred = torch.cat(preds)
    return (pred == d['labels'][list(indices)]).float().mean().item(), pred

@torch.no_grad()
def validation_loss(steering):
    shifts = steering(20)  # Use the learned strength with validation gate sharpness.
    total = torch.zeros((), device=device)
    for x, y in batches(val, torch.as_tensor(val_indices)):
        total += F.cross_entropy(logits(x, shifts)[:, answers], y, reduction='sum')
    return total.item() / len(val_indices)


def load_pairs():
    data = torch.load(DATA_DIR / "train_augment.pt", map_location="cpu", weights_only=True)
    a, b = data["original"], data["permuted"]
    if data["model"] != MODEL or data["source"] != "openlifescienceai/medmcqa":
        raise ValueError("Unexpected dataset or model")
    n = len(a["ids"])
    if n != len(set(a["ids"])) or any(a[key] != b[key] for key in ("ids", "questions")):
        raise ValueError("Pair IDs or questions are misaligned")
    for view in (a, b):
        if len(view["options"]) != n or view["labels"].shape != (n,) or len(view["questions"]) != n:
            raise ValueError("Inconsistent pair counts")
        if not torch.isin(view["labels"], torch.arange(4)).all():
            raise ValueError("Invalid label")
    # Replay the notebook's rejection sampling, including duplicate option texts.
    gen = torch.Generator().manual_seed(int(data["seed"]))
    inverse = []
    for i, (gold, moved) in enumerate(zip(a["labels"].tolist(), b["labels"].tolist())):
        while True:
            order = torch.randperm(4, generator=gen).tolist()
            if order[gold] != gold:
                break
        if order[moved] != gold or [a["options"][i][j] for j in order] != b["options"][i]:
            raise ValueError(f"Shuffle replay mismatch at row {i}")
        inverse.append([order.index(j) for j in range(4)])
    return dict(a, subset_sizes=data["subset_sizes"]), b, torch.tensor(inverse)


def paired_batches(order):
    # First half originals, second half the matching shuffled prompts.
    for idx in order.split(BATCH // 2):
        texts = [prompt(d["questions"][i], d["options"][i])
                 for d in (train, shuffled) for i in idx.tolist()]
        inputs = tok(texts, padding=True, return_tensors="pt").to(device)
        labels = torch.cat([d["labels"][idx] for d in (train, shuffled)])
        yield inputs, labels.to(device), inverse[idx].to(device)


def paired_loss(scores, labels, mapping, weight):
    ce = F.cross_entropy(scores, labels)
    original, permuted = scores.chunk(2)
    log_p = F.log_softmax(original, dim=-1)
    log_q = F.log_softmax(permuted.gather(1, mapping), dim=-1)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2)
    js = 0.5 * (log_p.exp() * (log_p - log_m) +
                log_q.exp() * (log_q - log_m)).sum(dim=-1).mean()
    return ce + weight * js if weight else ce, ce, js


def new_steering():
    return Steering(model.config.hidden_size, len(model.model.layers)).to(device)

def fit(pct):
    torch.manual_seed(SEED)
    assert 0 < pct <= 100
    count = train['subset_sizes'].get(pct, max(1, len(train['labels'])*pct//100))
    s = new_steering()
    opt = torch.optim.AdamW([
        dict(params=[s.v], lr=2e-3), dict(params=[s.raw], lr=1e-2),
        dict(params=[s.gate_weight, s.gate_bias], lr=2e-3),
        dict(params=[s.bounds], lr=5e-2)], weight_decay=0.01)
    steps = (2 * count + BATCH - 1)//BATCH
    total = EPOCHS * steps
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    history = []
    best = None
    baseline, _ = evaluate(val, val_indices, None)
    log.info("Baseline validation accuracy %.5f", baseline)
    for epoch in range(EPOCHS):
        loss_sum = ce_sum = js_sum = correct = seen = 0
        for step, (x, y, mapping) in enumerate(paired_batches(torch.randperm(count)), 1):
            k = 5 + 15 * schedule.last_epoch / max(1, total-1)
            for attempt in range(16):
                opt.zero_grad(set_to_none=True)
                scores = logits(x, s(k))
                loss, ce, js = paired_loss(scores[:, answers], y, mapping, WEIGHT)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite answer loss')
                scaler.scale(loss).backward()
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale:
                    break
            else:
                raise FloatingPointError('Repeated gradient overflow')
            schedule.step()
            seen += len(y)
            ce_sum += ce.item() * len(y)
            js_sum += js.item() * len(y)
            loss_sum += loss.item() * len(y)
            correct += (scores.detach()[:, answers].argmax(1) == y).sum().item()
            if step % 100 == 0:
                log.info("Epoch %d step %d/%d mean loss %.5f", epoch+1, step, steps, loss_sum/seen)
        row = dict(epoch=epoch+1, loss=loss_sum/seen, online_acc=correct/seen,
                   supervised_loss=ce_sum/seen, js_loss=js_sum/seen, consistency_weight=WEIGHT,
                   strength=F.softplus(s.raw).item(), bounds=s.bounds.tolist(), k=k)
        row['val_loss'] = validation_loss(s)
        row['val_loss_strength'] = row['strength']
        sweep = [dict(strength=0., val_acc=baseline)]
        with torch.no_grad():
            for factor in (0.5, 1., 2.):
                strength = row['strength'] * factor
                acc, _ = evaluate(val, val_indices, s(20, strength))
                sweep.append(dict(strength=strength, val_acc=acc))
        winner = max(sweep, key=lambda item: item['val_acc'])
        validation = dict(sweep=sweep, selected=winner['strength'], k=20)
        row['validation'] = validation
        history.append(row)
        log.info("%s", json.dumps(row))
        with (OUT / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        if best is None or winner['val_acc'] > best['val_acc']:
            best = dict(epoch=epoch+1, **winner, k=20)
            checkpoint = dict(method='augmented_gated_steering', consistency_weight=WEIGHT,
                              state={key: value.cpu() for key, value in s.state_dict().items()},
                              model=MODEL, revision=revision, seed=SEED, count=count,
                              history=history, batch=BATCH, pct=pct, epochs=EPOCHS,
                              validation=validation, best=best)
            tmp = OUT / "best.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(OUT / "best.pt")
            (OUT / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    log.info("Best validation result %s", best)


def main():
    global shuffled, inverse, WEIGHT
    global OUT, EPOCHS, BATCH, train, val, val_indices, answers, tokenizer, tok, model, device, revision
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, type=int, choices=[10, 25, 50, 100])
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Total prompts per batch, 2 per training pair (default: 32)")
    parser.add_argument("--gpu-id", type=int, default=0,
                        help="Index among visible CUDA GPUs (default: 0)")
    parser.add_argument("--consistency-weight", type=float, default=0.0,
                        help="Jensen-Shannon coefficient, default 0 for augmentation alone")
    args = parser.parse_args()
    WEIGHT = args.consistency_weight
    if not math.isfinite(WEIGHT) or WEIGHT < 0:
        parser.error("--consistency-weight must be finite and nonnegative")
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error("--batch-size must be positive and even")
    BATCH = args.batch_size
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    EPOCHS = args.epochs
    if not torch.cuda.is_available():
        raise RuntimeError("This script requires a CUDA GPU")
    if not 0 <= args.gpu_id < torch.cuda.device_count():
        parser.error(f"--gpu-id must be between 0 and {torch.cuda.device_count() - 1}")
    torch.cuda.set_device(args.gpu_id)
    args.out.mkdir(parents=True, exist_ok=True)
    OUT = Path(mkdtemp(prefix=f"aug_gated_js{WEIGHT:g}_s{args.split}_e{EPOCHS}_", dir=args.out))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "train.log"), logging.StreamHandler()])
    log.info("Run directory %s", OUT.resolve())
    log.info("Using cuda:%d", args.gpu_id)
    train, shuffled, inverse = load_pairs()
    val = load_split("val.pt")
    log.info("Using %d pairs, consistency weight %g", train["subset_sizes"][args.split], WEIGHT)
    assert set(train['ids']).isdisjoint(val['ids'])
    val_indices = range(len(val['ids']))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import model_info

    token = HF_TOKEN.strip() or None
    revision = model_info(MODEL, token=token).sha
    log.info("Model %s revision %s GPU %s seed %d batch %d", MODEL, revision,
             torch.cuda.get_device_name(), SEED, BATCH)
    tokenizer = tok = AutoTokenizer.from_pretrained(MODEL, revision=revision, token=token)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, token=token, dtype=torch.float16
    ).cuda().eval().requires_grad_(False)
    device = model.device
    example = prompt(train['questions'][0], train['options'][0])
    answers = torch.tensor(continuation_ids(example), device=device)
    fit(args.split)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("Training failed")
        raise
