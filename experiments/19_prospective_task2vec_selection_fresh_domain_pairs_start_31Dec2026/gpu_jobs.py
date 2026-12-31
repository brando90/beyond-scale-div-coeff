"""Experiment 19 GPU worker. Job ids are 'pair,r,m' with pair in {1,2}; mode t2v or train (PREREG.md)."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

REV = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
PAIRS = {1: ('free_law', 'nih_exporter'), 2: ('hacker_news', 'github')}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load(data, name):
    return np.load(data / f'{name}.npz')


def t2v_batches(data, pair, r, m):
    """8 A batches then 4 B batches, each 256 rows = 128 per domain."""
    out = {'A': [], 'B': []}
    rng = np.random.default_rng(192000 + 100 * pair + 10 * r + m)
    parts = {'A': [], 'B': []}
    for name in PAIRS[pair]:
        z = load(data, name)
        for draw in ('A', 'B'):
            rows = z['pool'][z[f'{draw}_m{m}_r{r}']]
            parts[draw].append(rows[rng.permutation(len(rows))])
    for draw, k in (('A', 8), ('B', 4)):
        for i in range(k):
            out[draw].append(np.concatenate([p[128 * i:128 * (i + 1)] for p in parts[draw]]).astype(np.int64))
    return out


def run_t2v(a, jobs):
    import torch
    import transformers
    sys.path.insert(0, str(a.src))
    from diversity.task2vec import Task2Vec
    model = transformers.AutoModelForCausalLM.from_pretrained('gpt2', revision=REV, torch_dtype=torch.float32).cuda()
    assert model.transformer.wte.weight is model.lm_head.weight
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    info = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name())
    for pair, r, m in jobs:
        dest = a.out / 't2v' / f'p{pair}_r{r}_m{m}.npz'
        if dest.exists():
            continue
        t0 = time.monotonic()
        vecs = {}
        for draw, batches in t2v_batches(a.data, pair, r, m).items():
            for i, ids in enumerate(batches):
                model.load_state_dict(init)
                ds = {'input_ids': torch.from_numpy(ids), 'attention_mask': torch.ones_like(torch.from_numpy(ids))}
                t = Task2Vec(model, classifier_opts={'epochs': 0, 'legacy_shift_mc_targets': False},
                             loader_opts={'batch_size': 8, 'num_workers': 0}, ignore_index=50256)
                torch.manual_seed(191000 + i + (8 if draw == 'B' else 0))
                t.compute_fisher(ds)
                v = t.extract_embedding(t.model).hessian.astype(np.float32)
                assert v.shape == (134993,) and np.isfinite(v).all() and v.min() >= 0 and v.sum() > 0
                vecs[f'{draw}{i}'] = v
                del t
        np.savez(dest, **vecs)
        rec = dict(**info, pair=pair, r=r, m=m, seconds=time.monotonic() - t0,
                   vectors={k: digest(v) for k, v in vecs.items()})
        (a.out / 't2v' / f'p{pair}_r{r}_m{m}.json').write_text(json.dumps(rec))
        print(f'T2V DONE p{pair} r{r} m{m} {rec["seconds"]:.1f}s', flush=True)


def run_train(a, jobs):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    c4 = np.fromfile(a.c4, dtype=np.uint16).astype(np.int64)
    c4 = np.stack([c4[129 * i:129 * (i + 1)] for i in range(2048)])
    for pair, r, m in jobs:
        dest = a.out / 'train' / f'p{pair}_r{r}_m{m}.json'
        if dest.exists():
            continue
        seed = 193000 + 100 * pair + 10 * r + m
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        zs = [load(a.data, n) for n in PAIRS[pair]]
        train = torch.from_numpy(np.concatenate([z['pool'][z[f'A_m{m}_r{r}']] for z in zs]).astype(np.int64))
        assert train.shape == (2048, 128)
        cfg = GPT2Config(n_layer=6, n_embd=384, n_head=6, n_positions=128, vocab_size=50257,
                         resid_pdrop=0.1, embd_pdrop=0.1, attn_pdrop=0.1)
        model = GPT2LMHeadModel(cfg).cuda()
        decay = [p for p in model.parameters() if p.dim() >= 2]
        nod = [p for p in model.parameters() if p.dim() < 2]
        opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': nod, 'weight_decay': 0.0}],
                                lr=6e-4, betas=(0.9, 0.95))
        steps, warm, bs = 400, 40, 32

        def lr_at(s):
            if s < warm:
                return 6e-4 * (s + 1) / warm
            return 6e-5 + 5.4e-4 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))
        order = np.concatenate([rng.permutation(2048) for _ in range(math.ceil(steps * bs / 2048))])
        model.train()
        t0 = time.monotonic()
        log = []
        for s in range(steps):
            for g in opt.param_groups:
                g['lr'] = lr_at(s)
            x = train[order[s * bs:(s + 1) * bs]].cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(input_ids=x[:, :-1]).logits
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if s % 50 == 0 or s == steps - 1:
                log.append((s, float(loss)))

        @torch.no_grad()
        def ce(arr):
            model.eval()
            out = []
            for i in range(0, len(arr), 256):
                x = torch.from_numpy(np.ascontiguousarray(arr[i:i + 256])).long().cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lg = model(input_ids=x[:, :-1]).logits.float()
                out.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1),
                                                             reduction='none').view(len(x), -1).mean(1).cpu())
            return torch.cat(out).numpy()
        per = {n: ce(z['test']) for n, z in zip(PAIRS[pair], zs)}
        c4ce = ce(c4)
        res = dict(pair=pair, r=r, m=m, seed=seed, tokens=steps * bs * 128, train_sha=digest(train.numpy()),
                   train_sec=time.monotonic() - t0, train_log=log,
                   test_ce={n: float(v.mean()) for n, v in per.items()},
                   ce=float(np.mean([v.mean() for v in per.values()])), c4_ce=float(c4ce.mean()),
                   gpu=torch.cuda.get_device_name())
        dest.write_text(json.dumps(res))
        print(f'TRAIN DONE p{pair} r{r} m{m} ce={res["ce"]:.4f} {res["train_sec"]:.1f}s', flush=True)
        del model, opt


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['t2v', 'train'])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--src', type=Path)
    p.add_argument('--c4', type=Path)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--nshards', type=int, required=True)
    a = p.parse_args()
    alljobs = [(pair, r, m) for pair in (1, 2) for r in range(3) for m in range(1, 9)]
    jobs = alljobs[a.shard::a.nshards]
    (run_t2v if a.mode == 't2v' else run_train)(a, jobs)
