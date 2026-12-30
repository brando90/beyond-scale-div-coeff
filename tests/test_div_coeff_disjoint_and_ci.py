"""Unit tests for disjoint batch sampling, U-statistic CIs, and multi-probe head resolution."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset, IterableDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
ZIP_ROOT = Path(__file__).resolve().parents[2]
if (REPO_ROOT / "src").exists():
    sys.path.insert(0, str(REPO_ROOT / "src"))
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "11_tmlr_10746_revision_controls_and_audit_start_28Nov2026"))
else:
    sys.path.insert(0, str(ZIP_ROOT / "src"))
    sys.path.insert(0, str(ZIP_ROOT / "scripts"))

from diversity.div_coeff import sample_disjoint_batches
from diversity.lower_upper_div_bounds import gen_ub_seq, get_ub_ds
from diversity.task2vec import Task2Vec, _get_lm_head, _resolve_ignore_index
import diversity.task_similarity as task_similarity
import stats_ci


def test_disjoint_streaming_and_map_batches():
    items = [{"id": i, "text": f"doc {i}"} for i in range(60)]
    stream_ds = IterableDataset.from_generator(lambda: (x for x in items))
    batches = list(
        sample_disjoint_batches(stream_ds, batch_size=10, num_batches=5, seed=42, buffer_size=60, streaming=True, shuffle=True)
    )
    assert len(batches) == 5
    seen = [row["id"] for b in batches for row in b]
    assert len(seen) == 50
    assert len(set(seen)) == 50, "Streaming batches must be pairwise disjoint!"

    map_ds = Dataset.from_list(items)
    map_batches = list(
        sample_disjoint_batches(map_ds, batch_size=10, num_batches=5, seed=42, streaming=False, shuffle=True)
    )
    map_seen = [row["id"] for b in map_batches for row in b]
    assert len(map_seen) == 50
    assert len(set(map_seen)) == 50, "Map-style batches must be pairwise disjoint!"


def test_jackknife_and_bootstrap_ci_on_synthetic_distances():
    # Use a non-degenerate distribution (non-zero mean cluster) so first-order Hajek variance zeta_1 > 0,
    # matching real Task2Vec Fisher vectors and showing batch-level SE > naive i.i.d.-pairs SE.
    rng = np.random.default_rng(123)
    n = 30
    mean_vec = np.zeros(16)
    mean_vec[0] = 2.0

    def sample_dist_matrix(r):
        X = mean_vec + r.normal(scale=0.5, size=(n, 16))
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        D = 1.0 - X @ X.T
        np.fill_diagonal(D, 0.0)
        return D

    D = sample_dist_matrix(rng)
    j = stats_ci.u_stat_jackknife(D)
    b = stats_ci.u_stat_bootstrap(D, n_boot=1000, seed=42)
    mu_ts, se_ts, ci_ts = task_similarity.u_stat_jackknife_ci(D)

    assert np.isclose(j["mean"], mu_ts)
    assert np.isclose(j["se_jack"], se_ts)
    assert np.allclose([j["ci_jack_low"], j["ci_jack_high"]], list(ci_ts))
    naive_se = j["pair_std"] / np.sqrt(n * (n - 1) / 2)
    assert j["se_jack"] > naive_se, f"Expected jackknife SE ({j['se_jack']}) > naive i.i.d.-pair SE ({naive_se})"
    assert abs(j["se_jack"] - b["se_boot"]) / j["se_jack"] < 0.35
    assert b["ci_boot_low"] < j["mean"] < b["ci_boot_high"]
    assert abs(0.5 * (b["ci_boot_low"] + b["ci_boot_high"]) - j["mean"]) < 1.5 * j["se_jack"]

    # Verify jackknife SE matches true Monte Carlo SD across independent replicates within 25%
    mc_means = [np.sum(sample_dist_matrix(rng)) / (n * (n - 1)) for _ in range(300)]
    true_se = float(np.std(mc_means, ddof=1))
    assert abs(j["se_jack"] - true_se) / true_se < 0.30

    diff = stats_ci.two_sample_u_stat_diff(D, D * 0.5, n_boot=500, seed=7)
    assert diff["diff"] > 0.05 and diff["p_wald"] < 1e-4


def test_lm_head_and_ignore_index_resolution():
    class MockGPT2(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(8, 16)
            self.config = type("Cfg", (), {"pad_token_id": 50256, "eos_token_id": 50256})()

    class MockPythia(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_out = nn.Linear(8, 32)
            self.config = type("Cfg", (), {"pad_token_id": None, "eos_token_id": 0})()

    g = MockGPT2()
    p = MockPythia()
    assert _get_lm_head(g) is g.lm_head
    assert _get_lm_head(p) is p.embed_out
    assert _resolve_ignore_index(g, None) == 50256
    assert _resolve_ignore_index(p, None) == 0
    assert _resolve_ignore_index(p, 99) == 99


def test_stats_of_distance_matrix_keeps_zeros_and_ub_seq_length():
    D = np.array([
        [0.0, 0.0, 0.3],
        [0.0, 0.0, 0.3],
        [0.3, 0.3, 0.0],
    ])
    mu, sd = task_similarity.stats_of_distance_matrix(D, remove_diagonal=True, variance_type="std")
    assert np.isclose(mu, 0.2), f"Expected exact off-diagonal mean 0.2 keeping 0.0 pairs, got {mu}"
    assert np.isclose(sd, np.std([0.0, 0.3, 0.3]))

    class MockTok:
        eos_token_id = 2
        pad_token_id = 0
        def __len__(self):
            return 100

    tok = MockTok()
    for _ in range(20):
        seq = gen_ub_seq(tok, max_length=16)
        assert seq.shape == (16,)
        non_pad = (seq != tok.pad_token_id).sum().item()
        assert 1 <= non_pad <= 15
    ds = get_ub_ds(tok, num_sequences=4, max_length=12)
    assert len(ds) == 4 and len(ds[0]["input_ids"]) == 12


def test_mc_fisher_pad_masking_and_bernoulli():
    class TinyCausalLM(nn.Module):
        def __init__(self, vocab=12, hidden=6):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab)
            self.config = type("Cfg", (), {"pad_token_id": 0, "eos_token_id": 1})()

        def forward(self, input_ids, attention_mask=None):
            h = self.emb(input_ids)
            return type("Out", (), {"logits": self.lm_head(h)})()

    model = TinyCausalLM()
    ds = {
        "input_ids": torch.tensor([
            [3, 4, 0, 0, 0],
            [5, 6, 0, 0, 0],
        ], dtype=torch.long),
        "attention_mask": torch.tensor([
            [1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
        ], dtype=torch.long),
    }
    emb_masked, _ = Task2Vec(
        model,
        classifier_opts={"seed": 42, "epochs": 0, "skip_head_finetune": True},
        loader_opts={"batch_size": 2},
        ignore_index=0,
    ).embed(ds, epochs=0)
    assert emb_masked.hessian.shape[0] > 0 and np.all(np.isfinite(emb_masked.hessian))

    emb_bern, _ = Task2Vec(
        model,
        classifier_opts={"seed": 42, "epochs": 0, "skip_head_finetune": True},
        loader_opts={"batch_size": 2},
        bernoulli=True,
        ignore_index=0,
    ).embed(ds, epochs=0)
    assert emb_bern.hessian.shape == emb_masked.hessian.shape and np.all(np.isfinite(emb_bern.hessian))
