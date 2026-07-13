"""GPU-side ESM embedding + LLR extraction for the three ESM models.

Context: BRCA2 hypomorph triage. We need, per variant, a mut-window and wt-window
mean-pooled embedding (so we can form both the mut-wt delta and raw mut-space
distances) plus a masked-marginal LLR, from each of ESM-C, ESM2 and ESM-1b.

- ESM-C  = Synthyra/ESMplusplus_large (custom HF arch, trust_remote_code). Reuses the
  battle-tested helpers already in dms_contrastive so the projection head sees exactly
  the embeddings it was trained on.
- ESM2   = facebook/esm2_t33_650M_UR50D (standard transformers Esm, dim 1280).
- ESM-1b = facebook/esm1b_t33_650M_UR50S (standard transformers Esm, dim 1280).

ESM2/ESM-1b share one generic transformers code path (EsmForMaskedLM: base model for
embeddings, LM head for LLR). All windowing is done by the shared dms_contrastive
`make_windows` (centered, exactly `window_size` residues) so BRCA2's 3418-aa sequence
is handled identically to training and within ESM's ~1022-token context.
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# ESM-C revision pin used throughout dms_contrastive (keep identical for cache reuse).
ESMC_REPO = "Synthyra/ESMplusplus_large"
ESMC_REVISION = "097dfabfdd13d25847dcac278b5f49a1f133e885"

MODEL_REPOS = {
    "esmc": ESMC_REPO,
    "esm2": "facebook/esm2_t33_650M_UR50D",
    "esm1b": "facebook/esm1b_t33_650M_UR50S",
}
MODEL_DIMS = {"esmc": 1152, "esm2": 1280, "esm1b": 1280}


def add_dms_contrastive_to_path(root):
    if root not in sys.path:
        sys.path.insert(0, root)


def load_model(model_key, cache_dir, device, dms_contrastive_root):
    """Return (model, tokenizer, kind). kind in {'esmc', 'hf_esm'} selects the code path."""
    if model_key == "esmc":
        from transformers import AutoModelForMaskedLM
        model = AutoModelForMaskedLM.from_pretrained(
            ESMC_REPO, revision=ESMC_REVISION, trust_remote_code=True, cache_dir=cache_dir,
        )
        tokenizer = model.tokenizer
        model.eval().to(device)
        return model, tokenizer, "esmc"
    if model_key in ("esm2", "esm1b"):
        from transformers import AutoTokenizer, EsmForMaskedLM
        repo = MODEL_REPOS[model_key]
        tokenizer = AutoTokenizer.from_pretrained(repo, cache_dir=cache_dir)
        model = EsmForMaskedLM.from_pretrained(repo, cache_dir=cache_dir)
        model.eval().to(device)
        return model, tokenizer, "hf_esm"
    raise ValueError(f"Unknown model_key {model_key!r}")


# ---------------------------------------------------------------------------
# ESM-C path: delegate to the exact dms_contrastive helpers.
# ---------------------------------------------------------------------------
def _esmc_embed(sequences, tokenizer, model, device, batch_size, dms_contrastive_root):
    add_dms_contrastive_to_path(dms_contrastive_root)
    from inference.extract_pc1_embeddings import run_esm_batches
    with torch.no_grad():
        return run_esm_batches(sequences, tokenizer, model, device, batch_size).cpu().numpy()


def _esmc_llr(wt_windows, mut_aas, local_positions, tokenizer, model, device, batch_size,
              dms_contrastive_root):
    add_dms_contrastive_to_path(dms_contrastive_root)
    from inference.extract_pc1_embeddings import compute_esmc_llr
    return compute_esmc_llr(wt_windows, mut_aas, local_positions, tokenizer, model,
                            device, batch_size)


# ---------------------------------------------------------------------------
# Generic transformers Esm path (ESM2 / ESM-1b).
# ---------------------------------------------------------------------------
def _hf_esm_embed(sequences, tokenizer, model, device, batch_size):
    """Attention-masked mean pool over residue tokens, excluding CLS and EOS."""
    embs = []
    for i in tqdm(range(0, len(sequences), batch_size), desc="HF-ESM embeddings", unit="batch"):
        batch = sequences[i:i + batch_size]
        enc = tokenizer(batch, padding=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model.esm(input_ids=input_ids, attention_mask=attn)
        hidden = out.last_hidden_state  # (B, L, D)
        mask = attn.bool().clone()
        mask[:, 0] = False  # CLS
        lengths = attn.sum(dim=1)
        mask[torch.arange(mask.size(0), device=device), lengths - 1] = False  # EOS
        m = mask.unsqueeze(-1).float()
        pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        embs.append(pooled.cpu().numpy())
    return np.concatenate(embs, axis=0)


def _hf_esm_llr(wt_windows, mut_aas, local_positions, tokenizer, model, device, batch_size):
    """Masked-marginal LLR = logP(mut|masked) - logP(wt|masked), matching ESM-C convention."""
    mask_tok = tokenizer.mask_token
    masked, wt_aas = [], []
    for wt_win, lp in zip(wt_windows, local_positions):
        wt_aas.append(wt_win[lp])
        masked.append(wt_win[:lp] + mask_tok + wt_win[lp + 1:])
    scores = []
    for i in tqdm(range(0, len(masked), batch_size), desc="HF-ESM LLR", unit="batch"):
        bm = masked[i:i + batch_size]
        bmut = mut_aas[i:i + batch_size]
        bwt = wt_aas[i:i + batch_size]
        blp = local_positions[i:i + batch_size]
        enc = tokenizer(bm, padding=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attn).logits
        logp = F.log_softmax(logits, dim=-1)
        for j, (mut_aa, wt_aa, lp) in enumerate(zip(bmut, bwt, blp)):
            tok_pos = lp + 1  # +1 for CLS
            mut_id = tokenizer.convert_tokens_to_ids(mut_aa)
            wt_id = tokenizer.convert_tokens_to_ids(wt_aa)
            scores.append((logp[j, tok_pos, mut_id] - logp[j, tok_pos, wt_id]).item())
    return np.array(scores, dtype=np.float32)


def embed_meanpool(sequences, model, tokenizer, kind, device, batch_size,
                   dms_contrastive_root):
    if kind == "esmc":
        return _esmc_embed(sequences, tokenizer, model, device, batch_size, dms_contrastive_root)
    return _hf_esm_embed(sequences, tokenizer, model, device, batch_size)


def compute_llr(wt_windows, mut_aas, local_positions, model, tokenizer, kind, device,
                batch_size, dms_contrastive_root):
    if kind == "esmc":
        return _esmc_llr(wt_windows, mut_aas, local_positions, tokenizer, model, device,
                         batch_size, dms_contrastive_root)
    return _hf_esm_llr(wt_windows, mut_aas, local_positions, tokenizer, model, device,
                       batch_size)


def load_projection_head(run_dir, esm_dim, device, dms_contrastive_root):
    """Load the trained ContrastiveNetwork projection head (ESM-C only)."""
    add_dms_contrastive_to_path(dms_contrastive_root)
    from src.models import ContrastiveNetwork
    from inference.extract_pc1_embeddings import load_model_args
    margs = load_model_args(run_dir)
    hidden_dims = margs.get("hidden_dims", [512, 256, 128])
    normalize_output = margs.get("normalize_output", False) and not margs.get("no_normalize_output", False)
    normalize_to_wt = margs.get("normalize_to_wt", True)
    dropout = margs.get("dropout", 0.0)
    pooling_mode = margs.get("pooling_mode", "mean")
    input_dim = margs.get("input_dim") or esm_dim
    print(f"  projection head: input_dim={input_dim} hidden_dims={hidden_dims} "
          f"normalize_to_wt={normalize_to_wt} normalize_output={normalize_output}")
    net = ContrastiveNetwork(
        input_dim=input_dim, hidden_dims=hidden_dims, normalize_output=normalize_output,
        normalize_to_wt=normalize_to_wt, dropout=dropout, use_lora=False,
        pooling_mode=pooling_mode,
    ).to(device)
    ckpt = torch.load(os.path.join(run_dir, "model.pt"), map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, hidden_dims[-1]


def project(net, mut_embs, wt_embs, device, batch_size=256):
    """Run the projection head on (mut, wt) raw ESM-C embeddings -> (N, P) projections."""
    mut = torch.as_tensor(np.asarray(mut_embs), dtype=torch.float32)
    wt = torch.as_tensor(np.asarray(wt_embs), dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(mut), batch_size):
            batch = {"embeddings": mut[i:i + batch_size].to(device),
                     "wt_embeddings": wt[i:i + batch_size].to(device)}
            out.append(net(batch).cpu().numpy())
    return np.concatenate(out, axis=0)
