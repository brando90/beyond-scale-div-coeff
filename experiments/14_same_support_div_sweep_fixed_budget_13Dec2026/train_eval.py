"""Exp 14: train a small GPT-2 at a fixed token budget on a USPTO/PubMed mixture with PubMed fraction p; eval held-out CE."""
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch
from transformers import GPT2Config, GPT2LMHeadModel

P = argparse.ArgumentParser()
P.add_argument("--data", type=Path, required=True); P.add_argument("--out", type=Path, required=True)
P.add_argument("--p_pubmed", type=float, required=True); P.add_argument("--seed", type=int, required=True)
P.add_argument("--tokens", type=int, default=50_000_000); P.add_argument("--bs", type=int, default=64)
P.add_argument("--ctx", type=int, default=512); P.add_argument("--lr", type=float, default=6e-4)
P.add_argument("--warmup", type=int, default=100); P.add_argument("--n_layer", type=int, default=6)
P.add_argument("--n_embd", type=int, default=512); P.add_argument("--n_head", type=int, default=8)
P.add_argument("--max_steps", type=int, default=None)
P.add_argument("--micro_bs", type=int, default=16)  # grad accumulation: same effective batch (bs), fits 16 GB GPUs
P.add_argument("--uspto_bin", type=str, default=None); P.add_argument("--pubmed_bin", type=str, default=None); P.add_argument("--tag", type=str, default=None)
a = P.parse_args()
tag = (a.tag or f"p{int(round(a.p_pubmed*100)):03d}") + f"_s{a.seed}"
a.out.mkdir(parents=True, exist_ok=True)
if (a.out / f"{tag}.json").exists(): print("exists, skip", tag); raise SystemExit
torch.manual_seed(a.seed); rng = np.random.default_rng(1000 + a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
U = np.memmap(a.uspto_bin or a.data / "uspto_train.bin", dtype=np.uint16, mode="r")
M = np.memmap(a.pubmed_bin or a.data / "pubmed_train.bin", dtype=np.uint16, mode="r")
def batch():
    src = rng.random(a.bs) < a.p_pubmed
    rows = []
    for s in src:
        arr = M if s else U
        i = rng.integers(0, len(arr) - a.ctx - 1)
        rows.append(torch.from_numpy(arr[i : i + a.ctx + 1].astype(np.int64)))
    x = torch.stack(rows).to(dev, non_blocking=True)
    return x[:, :-1], x[:, 1:], float(src.mean())
cfg = GPT2Config(n_layer=a.n_layer, n_embd=a.n_embd, n_head=a.n_head, n_positions=a.ctx, vocab_size=50257,
                 resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
try: model = GPT2LMHeadModel._from_config(cfg, attn_implementation="sdpa").to(dev)
except Exception: model = GPT2LMHeadModel(cfg).to(dev)
nparam = sum(p.numel() for p in model.parameters())
steps = a.max_steps or a.tokens // (a.bs * a.ctx)
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]; nod = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=(dev == "cuda"))
def lr_at(s):
    if s < a.warmup: return a.lr * (s + 1) / a.warmup
    return 0.1 * a.lr + 0.9 * a.lr * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, steps - a.warmup)))
model.train(); t0 = time.time(); frac = []; log = []
for s in range(steps):
    for g in opt.param_groups: g["lr"] = lr_at(s)
    x, y, f = batch(); frac.append(f)
    opt.zero_grad(set_to_none=True); loss = 0.0
    for c in range(0, a.bs, a.micro_bs):  # identical batch and math as one 64-row step; split only for memory
        xc, yc = x[c:c + a.micro_bs], y[c:c + a.micro_bs]
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits = model(input_ids=xc).logits
            lc = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), yc.reshape(-1)) * (len(xc) / a.bs)
        lc.backward(); loss = loss + lc.detach()
        del logits, lc
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if s % 100 == 0 or s == steps - 1:
        el = time.time() - t0; log.append((s, float(loss), el))
        print(f"[{tag}] step {s}/{steps} loss {loss.item():.4f} {el:.0f}s tok/s {(s+1)*a.bs*a.ctx/el:.0f}", flush=True)
train_sec = time.time() - t0

@torch.no_grad()
def eval_bin(path, max_windows=int(__import__("os").environ.get("EXP14_MAX_EVAL_WINDOWS", "0")) or None):
    arr = np.fromfile(path, dtype=np.uint16).astype(np.int64)
    n = (len(arr) - 1) // a.ctx
    if max_windows: n = min(n, max_windows)
    model.eval(); losses = []
    for i in range(0, n, 16):
        idx = range(i, min(n, i + 16))
        x = torch.stack([torch.from_numpy(arr[j*a.ctx : j*a.ctx + a.ctx + 1]) for j in idx]).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            lg = model(input_ids=x[:, :-1]).logits.float()
        l = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(len(idx), -1).mean(1)
        losses.append(l.cpu())
    return torch.cat(losses).numpy()
res = {"tag": tag, "p_pubmed": a.p_pubmed, "seed": a.seed, "n_params": nparam, "steps": steps,
       "tokens": steps * a.bs * a.ctx, "realized_pubmed_frac": float(np.mean(frac)), "train_sec": train_sec,
       "args": {k: str(v) for k, v in vars(a).items()}, "train_log": log, "eval": {}}
for name in ["c4_val", "wikitext103_val", "uspto_val", "pubmed_val"]:
    w = eval_bin(a.data / f"{name}.bin")
    np.save(a.out / f"{tag}_{name}_window_nll.npy", w.astype(np.float32))
    res["eval"][name] = {"ce": float(w.mean()), "n_windows": int(len(w))}
    print(f"[{tag}] {name} CE {w.mean():.4f} ({len(w)} windows)", flush=True)
json.dump(res, open(a.out / f"{tag}.json", "w"), indent=1)
print("DONE", tag, flush=True)
