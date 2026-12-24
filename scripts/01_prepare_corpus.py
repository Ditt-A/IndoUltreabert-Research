#!/usr/bin/env python3
"""
Stream and build a deduplicated, leak-audited 2.0B-token (or 200M-token) Indonesian CPT dataset
from FineWeb-2 (ind_Latn, 72.5%), Indo4B (20%), and Indonesian Wikipedia (7.5%).
Saves packed L=512 uint32 memmap shards + traceable manifest.json.
"""

import argparse, hashlib, json, os, sys
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from looped_indoultrabert.data.corpus import compute_source_quotas


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def load_forbidden_hashes(eval_paths):
    forbidden = set()
    for p in eval_paths:
        if p and os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        forbidden.add(_norm_hash(line))
    return forbidden


def stream_and_pack(source_cfg, target_tokens, tokenizer, forbidden, seq_len=512):
    from datasets import load_dataset
    ds = load_dataset(source_cfg["hf_dataset"], source_cfg.get("subset"), split="train", streaming=True)
    seen = set()
    buf = []
    chunks = []
    collected = 0

    for row in ds:
        text = row.get("text") or row.get("content") or ""
        if len(text) < 80:
            continue
        h = _norm_hash(text)
        if h in forbidden or h in seen:
            continue
        seen.add(h)
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids.append(tokenizer.eos_token_id or tokenizer.sep_token_id)
        buf.extend(ids)
        while len(buf) >= seq_len:
            chunks.append(np.array(buf[:seq_len], dtype=np.uint32))
            buf = buf[seq_len:]
            collected += seq_len
            if collected >= target_tokens:
                return np.stack(chunks, axis=0), len(seen)
    return (np.stack(chunks, axis=0) if chunks else np.zeros((0, seq_len), dtype=np.uint32)), len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-config", default="configs/base_wd.yaml")
    ap.add_argument("--regime-config", default="configs/regimes/fullscale_2b.yaml")
    ap.add_argument("--out-dir", default="data_cache/cpt_2b")
    ap.add_argument("--eval-leak-files", nargs="*", default=[])
    args = ap.parse_args()

    from transformers import AutoTokenizer
    with open(args.base_config) as f:
        base = yaml.safe_load(f)
    with open(args.regime_config) as f:
        reg = yaml.safe_load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base["backbone"]["model_name"], revision=base["backbone"]["revision"])
    forbidden = load_forbidden_hashes(args.eval_leak_files)
    scale = float(reg["eligible_tokens"]) / float(base["corpus_mix"]["total_target_tokens"])
    quotas = compute_source_quotas(base["corpus_mix"])

    manifest = {"regime": reg["name"], "target_tokens": int(reg["eligible_tokens"]), "sources": {}}
    all_shards = []
    for src in base["corpus_mix"]["sources"]:
        if "hf_dataset" not in src:
            print(f"[INFO] Skipping local-only source {src['name']}; provide local path if needed.")
            continue
        q_tok = int(round(quotas[src["name"]] * scale))
        print(f"Streaming {src['name']} ({q_tok:,d} tokens)...")
        arr, n_docs = stream_and_pack(src, q_tok, tokenizer, forbidden, seq_len=base["backbone"]["max_seq_len"])
        shard_path = os.path.join(args.out_dir, f"{src['name']}.npy")
        np.save(shard_path, arr)
        all_shards.append(shard_path)
        manifest["sources"][src["name"]] = {"docs": n_docs, "sequences": int(arr.shape[0]), "tokens": int(arr.size), "file": shard_path}

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Saved corpus manifest to", os.path.join(args.out_dir, "manifest.json"))


if __name__ == "__main__":
    main()
