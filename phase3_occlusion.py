"""Phase 3: Attention-Based Patch-Occlusion Fidelity & 7x7 Attention Heatmaps.

Implements Proposal Section V.D:
  - Extracts real decoder-to-prefix attention (Patch MLP) and composed
    token-to-query x query-to-patch cross-attention (Query Resampler) for
    generated concrete object noun tokens.
  - Evaluates patch-occlusion fidelity via Delta log p(w) using in-distribution
    mean-patch masking (top-k vs. low-k vs. random controls).
  - Computes Spearman rank correlation between attention scores and
    leave-one-patch-out probability drops.
  - Saves 7x7 attention heatmaps overlaid on qualitative test images.
"""

import argparse
import json
import os
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
from transformers import GPT2Tokenizer

from models import CaptionBaselineModel

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "of", "to", "for", "with", "by", "from",
    "and", "or", "is", "are", "was", "were", "be", "being", "been", "that", "this",
    "it", "as", "into", "over", "under", "near", "next", "front", "back", "side",
    "up", "down", "out", "off", "through", "while", "his", "her", "their", "its",
    "two", "three", "four", "some", "other", "another", "very", "wearing", "standing",
    "sitting", "running", "walking", "jumping", "playing", "holding", "looking",
}


def load_model(ckpt_path: str, device: torch.device) -> CaptionBaselineModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    model = CaptionBaselineModel(
        connector_type=ckpt_args.get("connector_type", "global_linear"),
        prefix_length=ckpt_args.get("prefix_length", 1),
        use_lora=ckpt_args.get("use_lora", False),
        lora_r=ckpt_args.get("lora_r", 8),
        lora_alpha=ckpt_args.get("lora_alpha", 16),
        lora_dropout=ckpt_args.get("lora_dropout", 0.05),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    # Force eager attention so output_attentions=True works reliably across transformers versions
    try:
        model.gpt.config._attn_implementation = "eager"
    except Exception:
        pass
    return model


def pick_object_token_pos(token_ids: list[int], tokenizer: GPT2Tokenizer):
    """Pick the first likely concrete object noun token (skipping articles/verbs/stopwords)."""
    for pos in range(1, len(token_ids)):
        word = tokenizer.decode([token_ids[pos]]).strip().lower()
        if re.fullmatch(r"[a-z]{3,}", word) and word not in STOPWORDS:
            return pos, token_ids[pos], word
    # Fallback: second token if caption is very short
    if len(token_ids) >= 2:
        return 1, token_ids[1], tokenizer.decode([token_ids[1]]).strip().lower()
    return None


@torch.no_grad()
def get_patch_attention_and_logprob(
    model: CaptionBaselineModel,
    patches: torch.Tensor,
    prefix_token_ids: list[int],
    target_tok_id: int,
    device: torch.device,
):
    """Run forward pass on [visual_prefix, c_{<t}] and return (log_prob(w), patch_scores[49])."""
    visual_prefix = model.connector(patches)  # [1, P, 768]
    p_len = visual_prefix.shape[1]

    if prefix_token_ids:
        tok_tensor = torch.tensor([prefix_token_ids], dtype=torch.long, device=device)
        text_embeds = model.gpt.get_input_embeddings()(tok_tensor)
        inputs_embeds = torch.cat([visual_prefix, text_embeds], dim=1)
    else:
        inputs_embeds = visual_prefix

    out = model.gpt(inputs_embeds=inputs_embeds, output_attentions=True)
    logits = out.logits[:, -1, :]
    log_prob = torch.log_softmax(logits, dim=-1)[0, target_tok_id].item()

    # Average GPT-2 attention across layers and heads from the last position to the visual prefix
    # out.attentions is a tuple of [1, num_heads, seq_len, seq_len]
    attn_stack = torch.stack([a[0] for a in out.attentions], dim=0)  # [L, H, S, S]
    tok_to_prefix = attn_stack[:, :, -1, :p_len].mean(dim=(0, 1))  # [P]

    if model.connector_type == "patch_mlp":
        patch_scores = tok_to_prefix.cpu().numpy()  # [49]
    elif model.connector_type == "query_resampler":
        # Compose token->query [16] with query->patch [16, 49]
        q2p = model.connector.last_cross_attn_weights.mean(dim=1)[0]  # [16, 49]
        patch_scores = torch.matmul(tok_to_prefix, q2p).cpu().numpy()  # [49]
    else:
        patch_scores = np.ones(49, dtype=np.float32) / 49.0

    return log_prob, patch_scores


def save_heatmap(img_path: str, patch_scores: np.ndarray, title: str, out_path: str):
    if not os.path.exists(img_path):
        return
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    grid = patch_scores.reshape(7, 7)
    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    axes[0].imshow(img)
    axes[0].set_title("Original Image", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(img)
    axes[1].imshow(
        np.array(Image.fromarray((grid * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)),
        cmap="jet",
        alpha=0.45,
    )
    axes[1].set_title(title, fontsize=10)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_model_occlusion(
    ckpt_path: str,
    test_cache: dict,
    audit_ids: list[str],
    tokenizer: GPT2Tokenizer,
    device: torch.device,
    k_mask: int = 10,
    spearman_n: int = 30,
    images_dir: str = None,
    heatmap_dir: str = None,
    seed: int = 42,
):
    rng = random.Random(seed)
    model = load_model(ckpt_path, device)
    id_to_idx = {img_id: i for i, img_id in enumerate(test_cache["image_ids"])}

    drops = {"top": [], "low": [], "random": []}
    spearmans = []
    saved_heatmaps = 0
    model_tag = os.path.splitext(os.path.basename(ckpt_path))[0]

    for i, img_id in enumerate(audit_ids):
        idx = id_to_idx[img_id]
        patches = test_cache["patch_features"][idx].unsqueeze(0).to(device, dtype=torch.float32)

        # Generate deterministic greedy caption to obtain target object token
        caption, _ = model.generate_caption(
            visual_feature=patches.squeeze(0),
            tokenizer=tokenizer,
            beam_size=1,
            max_new_tokens=30,
        )
        tok_ids = tokenizer.encode(caption.strip())
        picked = pick_object_token_pos(tok_ids, tokenizer)
        if picked is None:
            continue
        pos, target_tok_id, target_word = picked
        prefix_tok_ids = tok_ids[:pos]

        base_lp, patch_scores = get_patch_attention_and_logprob(
            model, patches, prefix_tok_ids, target_tok_id, device
        )

        # In-distribution mean-patch replacement vector
        mean_patch = patches.mean(dim=1, keepdim=True)  # [1, 1, 768]

        ranked = np.argsort(patch_scores)[::-1].tolist()
        top_idx = ranked[:k_mask]
        low_idx = ranked[-k_mask:]
        rand_idx = rng.sample(range(49), k_mask)

        for mode, mask_indices in [("top", top_idx), ("low", low_idx), ("random", rand_idx)]:
            masked = patches.clone()
            masked[:, mask_indices, :] = mean_patch
            m_lp, _ = get_patch_attention_and_logprob(
                model, masked, prefix_tok_ids, target_tok_id, device
            )
            drops[mode].append(base_lp - m_lp)

        # Leave-one-patch-out Spearman correlation on first `spearman_n` images
        if len(spearmans) < spearman_n:
            lopo_drops = []
            for p_i in range(49):
                masked = patches.clone()
                masked[:, p_i : p_i + 1, :] = mean_patch
                m_lp, _ = get_patch_attention_and_logprob(
                    model, masked, prefix_tok_ids, target_tok_id, device
                )
                lopo_drops.append(base_lp - m_lp)
            rho, _ = spearmanr(patch_scores, lopo_drops)
            if not np.isnan(rho):
                spearmans.append(float(rho))

        # Save up to 4 qualitative 7x7 attention heatmaps
        if images_dir and heatmap_dir and saved_heatmaps < 4:
            os.makedirs(heatmap_dir, exist_ok=True)
            img_path = os.path.join(images_dir, img_id)
            out_png = os.path.join(heatmap_dir, f"{model_tag}_{saved_heatmaps+1}_{target_word}.png")
            save_heatmap(img_path, patch_scores, f"Attn for '{target_word}'", out_png)
            saved_heatmaps += 1

    return {
        "n_evaluated": len(drops["top"]),
        "k_mask": k_mask,
        "masking": "mean_patch",
        "top_drop": {"mean": float(np.mean(drops["top"])), "std": float(np.std(drops["top"]))},
        "low_drop": {"mean": float(np.mean(drops["low"])), "std": float(np.std(drops["low"]))},
        "random_drop": {"mean": float(np.mean(drops["random"])), "std": float(np.std(drops["random"]))},
        "spearman_lopo": {
            "n": len(spearmans),
            "mean": float(np.mean(spearmans)) if spearmans else 0.0,
            "std": float(np.std(spearmans)) if spearmans else 0.0,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--cache_path", required=True)
    parser.add_argument("--audit_json", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--images_dir", default=None)
    parser.add_argument("--heatmap_dir", default=None)
    parser.add_argument("--k_mask", type=int, default=10)
    parser.add_argument("--spearman_n", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    with open(args.audit_json, "r", encoding="utf-8") as f:
        audit_ids = [x["image_id"] for x in json.load(f)]

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    targets = [
        "condA_patch_mlp_frozen_seed42_best.pt",
        "condB_query_resampler_frozen_seed42_best.pt",
        "condC_patch_mlp_lora_seed42_best.pt",
        "condD_query_resampler_lora_seed42_best.pt",
    ]

    results = {}
    for name in targets:
        ckpt_path = os.path.join(args.ckpt_dir, name)
        if not os.path.exists(ckpt_path):
            print(f"[SKIP] Not found: {ckpt_path}")
            continue
        print(f"Running real-attention occlusion on {name} ...")
        res = evaluate_model_occlusion(
            ckpt_path=ckpt_path,
            test_cache=test_cache,
            audit_ids=audit_ids,
            tokenizer=tokenizer,
            device=device,
            k_mask=args.k_mask,
            spearman_n=args.spearman_n,
            images_dir=args.images_dir,
            heatmap_dir=args.heatmap_dir,
        )
        results[name] = res
        print(" ", res)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved real-attention occlusion results to {args.out_json}")


if __name__ == "__main__":
    main()
