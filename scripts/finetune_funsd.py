"""Fine-tune a LayoutLMv3 checkpoint on entity labelling and report entity-level F1 (seqeval).

Tasks:
  * funsd: FUNSD (nielsr/funsd-layoutlmv3), segment-level boxes as provided
  * cord:  CORD v2 receipts (naver-clova-ix/cord-v2, CC BY 4.0), converted here to words,
           word-level 0-1000 boxes and BIO tags over its 29 line categories

Example:
    python scripts/finetune_funsd.py --model microsoft/layoutlmv3-base --seeds 1 2 3 4 5
    python scripts/finetune_funsd.py --task cord --model runs/funsd_pt/backbone --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import ClassLabel, Features, Sequence, Value, load_dataset
from datasets import Image as ImageFeature
from seqeval.metrics import f1_score
from torch.utils.data import DataLoader
from layoutlmv3_pretraining.tracking import RunTracker, write_json_atomic
from transformers import (LayoutLMv3ForTokenClassification, LiltForTokenClassification, LayoutLMv3ImageProcessor, LayoutLMv3Processor,
                          get_linear_schedule_with_warmup)

DEFAULTS = {"funsd": dict(steps=1000, lr=1e-5, batch_size=2), "cord": dict(steps=1000, lr=5e-5, batch_size=4),
            "vrdu": dict(steps=2000, lr=3e-5, batch_size=2)}
# --protocol strict / paper: see --help. paper: the LayoutLMv3 paper's settings (Sec. 3.3: 1,000 steps; FUNSD lr 1e-5, batch 16; CORD lr 5e-5,
# batch 64), labels on the first sub-token of each word only, and words cut off by the 512-token limit scored as
# missed (predicted "O") instead of being dropped from the evaluation.
PAPER = {"funsd": dict(steps=1000, lr=1e-5, batch_size=16), "cord": dict(steps=1000, lr=5e-5, batch_size=64),
         "vrdu": dict(steps=2000, lr=3e-5, batch_size=2)}


def encode(processor, examples, first_subword_only=False, stride=None, max_length=512, dynamic=False):
    """Encode examples; with `stride`, a document longer than 512 tokens becomes several overlapping windows
    (`stride` tokens of overlap) instead of being truncated, each with the full page image."""
    images = [im.convert("RGB") for im in examples["image"]]
    windows = dict(stride=stride, return_overflowing_tokens=True) if stride is not None else {}
    enc = processor(images, examples["tokens"], boxes=examples["bboxes"], word_labels=examples["ner_tags"],
                    truncation=True, padding=False if dynamic else "max_length", max_length=max_length, **windows)
    if first_subword_only:  # the tokenizer's own rule misses some words (e.g. "\u2610"/"\u2611" split in 2 tokens)
        counts = None
        if stride is not None:  # sub-tokens per word in the whole document, to find windows that start inside a word
            counts = [subword_counts(processor, t, b) for t, b in zip(examples["tokens"], examples["bboxes"])]
        for i, labels in enumerate(enc["labels"]):
            prev = None
            first = None
            if counts is not None:
                first = window_first_subwords(enc.word_ids(i), counts[enc["overflow_to_sample_mapping"][i]])
            for j, w in enumerate(enc.word_ids(i)):
                if w is None or w == prev or (first is not None and j not in first):
                    labels[j] = -100  # a window can start inside a word: its first sub-token is in the previous one
                elif labels[j] == -100:
                    raise ValueError(f"first sub-token of word {w} has no label")
                if w is not None:
                    prev = w
    return enc


def subword_counts(processor, tokens, boxes):
    """Number of sub-tokens of each word when the whole document is tokenized."""
    counts = [0] * len(tokens)
    for w in processor.tokenizer(tokens, boxes=boxes, truncation=False).word_ids():
        if w is not None:
            counts[w] += 1
    return counts


def window_first_subwords(word_ids, counts):
    """Positions in one window that hold the first sub-token of their word. A window can start inside a word; that
    word's first sub-token is then in the previous window, so the word only counts here if all its sub-tokens are."""
    in_window = {}
    for w in word_ids:
        if w is not None:
            in_window[w] = in_window.get(w, 0) + 1
    first, prev = set(), None
    for j, w in enumerate(word_ids):
        if w is not None and w != prev:
            starts_inside = prev is None and in_window[w] < counts[w]
            if not starts_inside:
                first.add(j)
        if w is not None:
            prev = w
    return first


def truncated_tags(processor, split, names, max_length=512):
    """Gold tags of the words that the token limit cuts off, per example (scored as missed in --protocol paper)."""
    tails = []
    for ex in split:
        enc = processor.tokenizer(ex["tokens"], boxes=ex["bboxes"], truncation=True, max_length=max_length)
        kept = max(w for w in enc.word_ids() if w is not None) + 1
        tails.append([names[t] for t in ex["ner_tags"][kept:]])
    return tails


def cord_to_token_classification(ground_truth, label2id):
    """One CORD v2 example -> words, word-level 0-1000 boxes and BIO tags (first word of a line: B-)."""
    gt = json.loads(ground_truth)
    w, h = gt["meta"]["image_size"]["width"], gt["meta"]["image_size"]["height"]
    tokens, boxes, tags = [], [], []
    for line in gt["valid_line"]:
        cat = line["category"]
        words = [x for x in line["words"] if x["text"].strip()]
        for j, word in enumerate(words):
            q = word["quad"]
            x0, x1 = min(q["x1"], q["x4"]), max(q["x2"], q["x3"])
            y0, y1 = min(q["y1"], q["y2"]), max(q["y3"], q["y4"])
            box = [int(1000 * min(max(x0 / w, 0), 1)), int(1000 * min(max(y0 / h, 0), 1)),
                   int(1000 * min(max(x1 / w, 0), 1)), int(1000 * min(max(y1 / h, 0), 1))]
            box[2], box[3] = max(box[2], box[0]), max(box[3], box[1])
            tokens.append(word["text"]); boxes.append(box)
            tags.append(label2id[("B-" if j == 0 else "I-") + cat.upper()])
    return {"tokens": tokens, "bboxes": boxes, "ner_tags": tags}


VRDU_DIR = os.environ.get("VRDU_PAGES", "/data/qbao775/datasets/vrdu/adbuy_pages_hf")


class LiltTokenClassifier(LiltForTokenClassification):
    """LiLT reads words and boxes only. It shares LayoutLMv3's tokenizer, so the data pipeline is the same and the page
    image is ignored."""

    def forward(self, pixel_values=None, **inputs):
        return super().forward(**inputs)


def load_task(task):
    if task == "funsd":
        return load_dataset("nielsr/funsd-layoutlmv3")
    if task == "vrdu":  # VRDU Ad-buy Forms pages, built by scripts/prepare_vrdu.py (official mixed-template split)
        from datasets import DatasetDict, load_from_disk
        d = load_from_disk(VRDU_DIR)
        return DatasetDict(train=d["train"].remove_columns(["doc", "page"]), test=d["test"].remove_columns(["doc", "page"]))
    raw = load_dataset("naver-clova-ix/cord-v2")
    cats = sorted({l["category"].upper() for s in raw for gt in raw[s]["ground_truth"]
                   for l in json.loads(gt)["valid_line"]})
    names = ["O"] + [f"{p}-{c}" for c in cats for p in ("B", "I")]
    label2id = {n: i for i, n in enumerate(names)}
    feats = Features({"tokens": Sequence(Value("string")), "bboxes": Sequence(Sequence(Value("int64"))),
                      "ner_tags": Sequence(ClassLabel(names=names)), "image": ImageFeature()})
    # only the JSON column is read, so the images are copied without being decoded and re-encoded
    return raw.map(lambda g: cord_to_token_classification(g, label2id), input_columns="ground_truth",
                   remove_columns=["ground_truth"], features=feats)


def make_dynamic_collate(pad_id, side, max_length, ernie):
    """Pad each batch to its longest document instead of to `max_length` (on the tokenizer's padding side).

    ERNIE-Layout numbers text positions from 0 across the left padding, so its real tokens move when the padding
    length changes. Passing position_ids = arange(n) + (max_length - n) puts every real token at the position it
    has when padded to max_length, so the outputs are the same as with fixed padding. LayoutLMv3 pads on the right and
    derives its positions from the non-padding tokens, so it needs nothing extra."""

    def collate(features):
        n = max(len(f["input_ids"]) for f in features)
        cols = {"input_ids": pad_id, "attention_mask": 0, "bbox": [0, 0, 0, 0], "labels": -100}
        batch = {}
        for key, value in cols.items():
            rows = []
            for f in features:
                seq = list(f[key]); fill = [value] * (n - len(seq))
                rows.append(fill + seq if side == "left" else seq + fill)
            batch[key] = torch.tensor(rows)
        batch["pixel_values"] = torch.stack([torch.as_tensor(f["pixel_values"]) for f in features])
        if ernie and side == "left":   # with right padding the positions start at 0 either way
            batch["position_ids"] = (torch.arange(n) + (max_length - n)).expand(len(features), -1).contiguous()
        return batch

    return collate


def evaluate(model, test, labels, device, tails=None, collate=None, preds=None, per_doc=None):
    """Entity F1 (seqeval) and mean token loss on the test split. Appends each labelled token's prediction to `preds`."""
    was_training = model.training
    model.eval(); y_true, y_pred, losses = [], [], []
    with torch.no_grad():
        for b in DataLoader(test, batch_size=8, collate_fn=collate):
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**b)
            losses.append(out.loss.item())
            pred = out.logits.argmax(-1)
            for p, l in zip(pred.cpu().tolist(), b["labels"].cpu().tolist()):
                keep = [(labels[pi], labels[li]) for pi, li in zip(p, l) if li != -100]
                y_pred.append([x for x, _ in keep]); y_true.append([y for _, y in keep])
                if preds is not None:
                    preds.extend(x for x, _ in keep)
    if tails is not None:  # words beyond the 512-token limit: gold tags kept, predicted "O"
        assert len(tails) == len(y_true)
        for t, p, tail in zip(y_true, y_pred, tails):
            t.extend(tail); p.extend(["O"] * len(tail))
    if was_training:
        model.train()
    if per_doc is not None:   # (gold tags, predicted tags) of every test document, in order
        per_doc.extend(zip(y_true, y_pred))
    return f1_score(y_true, y_pred), float(np.mean(losses))


MODEL_INPUTS = ("input_ids", "attention_mask", "bbox", "pixel_values", "labels")


def add_window_index(processor, examples, indices, paper, stride):
    """encode() with windows, plus each window's document index and word ids (-1 for special and padding tokens)."""
    enc = encode(processor, examples, paper, stride)
    enc["doc"] = [indices[i] for i in enc["overflow_to_sample_mapping"]]
    enc["word_ids"] = [[-1 if w is None else w for w in enc.word_ids(i)] for i in range(len(enc["input_ids"]))]
    del enc["overflow_to_sample_mapping"]
    return enc


def evaluate_windows(model, windows, gold, labels, device, per_doc=None):
    """Entity F1 over every word of every document, from overlapping windows. Each word takes the prediction of the
    window in which its first sub-token is farthest from the window's edges (the SQuAD doc_stride rule)."""
    was_training = model.training
    model.eval(); best, losses = {}, []  # (doc, word) -> (context, label id)
    with torch.no_grad():
        for b in DataLoader(windows, batch_size=8):
            inputs = {k: b[k].to(device) for k in MODEL_INPUTS}
            out = model(**inputs)
            losses.append(out.loss.item())
            pred = out.logits.argmax(-1).cpu().tolist()
            for p, l, wids, doc in zip(pred, b["labels"].tolist(), b["word_ids"].tolist(), b["doc"].tolist()):
                content = [j for j, w in enumerate(wids) if w >= 0]
                lo, hi = content[0], content[-1]
                for j in content:
                    if l[j] == -100:  # only first sub-tokens carry a label (--protocol strict/paper)
                        continue
                    context = min(j - lo, hi - j)
                    key = (doc, wids[j])
                    if key not in best or context > best[key][0]:
                        best[key] = (context, p[j])
    y_true, y_pred = [], []
    for doc, tags in enumerate(gold):
        missing = [w for w in range(len(tags)) if (doc, w) not in best]
        assert not missing, f"document {doc}: no window holds the first sub-token of words {missing[:5]}"
        y_true.append([labels[t] for t in tags])
        y_pred.append([labels[best[(doc, w)][1]] for w in range(len(tags))])
    if was_training:
        model.train()
    if per_doc is not None:   # (gold tags, predicted tags) of every test document, in order
        per_doc.extend(zip(y_true, y_pred))
    return f1_score(y_true, y_pred), float(np.mean(losses))


def run(ds, model_path, seed, steps, lr, batch_size, device, eval_at=(), paper=False, micro_batch=16, stride=None,
        family="layoutlmv3", extrapolation=False, max_length=512, extend_positions=False, sdpa=False,
        gradient_checkpointing=False, dynamic_padding=False, position_mode="copy", eval_flex=False,
        ernie_images="paddle", eval_both_images=False, ernie_padding_side="left", dump_docs=None,
        dump_dir=None):
    torch.manual_seed(seed); np.random.seed(seed)
    labels = ds["train"].features["ner_tags"].feature.names
    if family == "ernie-layout":
        from layoutlmv3_pretraining import ernie_layout
        processor, model, _ = ernie_layout.load(len(labels), model_path, extrapolation=extrapolation)
        # The port's tokenizer pads on the left, so with position_ids = arange(seq_len) a short document's tokens get
        # shifted positions; PaddleNLP pads on the right, so a document always starts at position 0
        processor.tokenizer.padding_side = ernie_padding_side
        if ernie_images == "readme":   # the port README's preprocessing: rescaled and normalised before the backbone
            processor.image_processor = LayoutLMv3ImageProcessor(apply_ocr=False)
        if extend_positions:
            ernie_layout.extend_position_embeddings(model, max_length, mode=position_mode)
    else:
        processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
    cols = ds["train"].column_names
    collate = None
    if stride is None:
        dyn = dynamic_padding
        train = ds["train"].map(lambda e: encode(processor, e, paper, max_length=max_length, dynamic=dyn), batched=True,
                                remove_columns=cols)
        test = ds["test"].map(lambda e: encode(processor, e, paper, max_length=max_length, dynamic=dyn), batched=True,
                              remove_columns=cols)
        tails = truncated_tags(processor, ds["test"], labels, max_length) if paper else None
        if dynamic_padding:
            tok = processor.tokenizer
            collate = make_dynamic_collate(tok.pad_token_id, tok.padding_side, max_length, family == "ernie-layout")
        score = lambda m, per_doc=None: evaluate(m, test, labels, device, tails, collate, per_doc=per_doc)  # noqa: E731
    else:  # --long_docs window: long documents become overlapping windows in training and evaluation
        train = ds["train"].map(lambda e, i: add_window_index(processor, e, i, paper, stride), batched=True,
                                with_indices=True, remove_columns=cols).remove_columns(["doc", "word_ids"])
        test = ds["test"].map(lambda e, i: add_window_index(processor, e, i, paper, stride), batched=True,
                              with_indices=True, remove_columns=cols)
        gold = ds["test"]["ner_tags"]
        score = lambda m, per_doc=None: evaluate_windows(m, test, gold, labels, device, per_doc)  # noqa: E731
    if collate is None:
        train.set_format("torch"); test.set_format("torch")
    else:  # ragged sequences: only the images become tensors here, the rest is padded per batch by `collate`
        for split in (train, test):
            split.set_format("torch", columns=["pixel_values"], output_all_columns=True)
    if family == "lilt":
        model = LiltTokenClassifier.from_pretrained(
            model_path, num_labels=len(labels), id2label=dict(enumerate(labels)),
            label2id={l: i for i, l in enumerate(labels)})
        if extend_positions:
            from layoutlmv3_pretraining.long_docs import extend_lilt_position_embeddings
            extend_lilt_position_embeddings(model.lilt, max_length, mode=position_mode)
    elif family == "layoutlmv3":
        model = LayoutLMv3ForTokenClassification.from_pretrained(
            model_path, num_labels=len(labels), id2label=dict(enumerate(labels)),
            label2id={l: i for i, l in enumerate(labels)})
        if extend_positions:
            from layoutlmv3_pretraining.long_docs import extend_position_embeddings
            extend_position_embeddings(model.layoutlmv3, max_length, mode=position_mode)
    from layoutlmv3_pretraining import long_docs
    attention = "sdpa" if sdpa is True else (sdpa or "eager")   # sdpa: False / True / an --attention name
    if attention != "eager" and family == "layoutlmv3":
        {"sdpa": long_docs.use_sdpa_attention, "lut": long_docs.use_lut_sdpa_attention,
         "chunked": long_docs.use_chunked_sdpa_attention, "flex": long_docs.use_flex_attention}[attention](model)
    checkpoint_encoder_layers = long_docs.checkpoint_encoder_layers
    if gradient_checkpointing:
        checkpoint_encoder_layers(model)
    model = model.to(device)
    g = torch.Generator().manual_seed(seed)
    accum = max(1, batch_size // micro_batch) if paper else 1
    assert batch_size % accum == 0
    loader = DataLoader(train, batch_size=batch_size // accum, shuffle=True, generator=g, drop_last=paper,
                        collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    # Learning curve (--eval_at): evaluation runs under no_grad in eval mode and uses no random numbers, so the
    # training trajectory and the final F1 are the same as without it.
    curve, window = [], []
    if 0 in eval_at:
        f1, loss = score(model)
        curve.append({"step": 0, "train_loss": None, "test_loss": round(loss, 4), "test_f1": round(f1, 4)})
    model.train(); step = 0; micro = 0
    while step < steps:
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss
            (loss / accum).backward(); window.append(loss.item()); micro += 1
            if micro % accum:
                continue
            opt.step(); sched.step(); opt.zero_grad(); step += 1
            if step in eval_at and step < steps:
                f1, tl = score(model)
                curve.append({"step": step, "train_loss": round(float(np.mean(window)), 4),
                              "test_loss": round(tl, 4), "test_f1": round(f1, 4)})
                window = []
            if step >= steps:
                break
    final_docs = [] if dump_dir else None
    f1, tl = score(model, final_docs)
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        write_json_atomic(os.path.join(dump_dir, f"seed{seed}.json"), [{"gold": t, "pred": p} for t, p in final_docs])
    if eval_at:
        curve.append({"step": steps, "train_loss": round(float(np.mean(window)), 4) if window else None,
                      "test_loss": round(tl, 4), "test_f1": round(f1, 4)})
    if dump_docs:
        docs = []
        evaluate(model, test, labels, device, tails, collate, per_doc=docs)
        with open(dump_docs, "w") as f:
            json.dump([{"gold": g, "pred": p} for g, p in docs], f)
    if eval_flex:
        curve.append({"flex": compare_attention(model, test, labels, device, tails, collate)})
    if eval_both_images:
        curve.append({"flex": compare_image_preprocessing(processor, model, ds, labels, device, paper, max_length,
                                                         tails, collate)})
    return f1, curve


def compare_image_preprocessing(processor, model, ds, labels, device, paper, max_length, tails, collate):
    """ERNIE-Layout: evaluate the trained model with the PaddleNLP preprocessing (0-255 pixels) and with the port
    README's (LayoutLMv3ImageProcessor defaults, normalised again by the backbone). Only the pixels differ."""
    from layoutlmv3_pretraining import ernie_layout

    trained_with = processor.image_processor
    out = {}
    for name, image_processor in (("paddle", ernie_layout.image_processor()),
                                  ("readme", LayoutLMv3ImageProcessor(apply_ocr=False))):
        processor.image_processor = image_processor
        test = ds["test"].map(lambda e: encode(processor, e, paper, max_length=max_length), batched=True,
                              remove_columns=ds["test"].column_names)
        test.set_format("torch")
        f1, _ = evaluate(model, test, labels, device, tails, collate)
        out[f"eval_{name}"] = {"f1": round(f1, 4)}
    processor.image_processor = trained_with
    return out


def compare_attention(model, test, labels, device, tails, collate, names=("lut", "chunked", "flex")):
    """Evaluate the trained model with its own attention, then re-patched with each of `names` (all exact): F1,
    token-level agreement with the first evaluation, time and peak memory."""
    from layoutlmv3_pretraining import long_docs

    patch = {"sdpa": long_docs.use_sdpa_attention, "lut": long_docs.use_lut_sdpa_attention,
             "chunked": long_docs.use_chunked_sdpa_attention, "flex": long_docs.use_flex_attention}

    def timed(m):
        preds = []
        evaluate(m, test.select(range(min(8, len(test)))), labels, device, None, collate)  # warm-up (compiles flex)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
        f1, _ = evaluate(m, test, labels, device, tails, collate, preds)
        torch.cuda.synchronize()
        return f1, preds, time.time() - t, torch.cuda.max_memory_allocated() / 2**30

    f1, ref, sec, mem = timed(model)
    out = {"trained": {"f1": round(f1, 4), "eval_seconds": round(sec, 1), "eval_peak_gib": round(mem, 2)}}
    for name in names:
        f1, preds, sec, mem = timed(patch[name](model))
        out[name] = {"f1": round(f1, 4), "token_agreement": round(float(np.mean([a == b for a, b in zip(ref, preds)])), 6),
                     "eval_seconds": round(sec, 1), "eval_peak_gib": round(mem, 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["funsd", "cord", "vrdu"], default="funsd")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--steps", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--out")
    ap.add_argument("--protocol", choices=["legacy", "strict", "paper"], default="legacy",
                    help="legacy: the settings of all results so far; strict: legacy batch sizes with first-sub-token "
                         "labels and truncated words scored as missed; paper: strict plus the paper's batch sizes (PAPER)")
    ap.add_argument("--micro_batch", type=int, default=16, help="--protocol paper: per-forward batch (accumulation)")
    ap.add_argument("--eval_at", type=int, nargs="*", default=[],
                    help="also evaluate at these fine-tuning steps (0 = before training) and save the learning curve")
    ap.add_argument("--long_docs", choices=["truncate", "window"], default="truncate",
                    help="truncate: cut documents at 512 tokens (all results so far); window: split long documents into "
                         "overlapping 512-token windows for training and evaluation and score every word "
                         "(needs --protocol strict or paper)")
    ap.add_argument("--window_stride", type=int, default=128, help="--long_docs window: tokens of overlap")
    ap.add_argument("--family", choices=["layoutlmv3", "ernie-layout", "lilt"], default="layoutlmv3",
                    help="ernie-layout: --model Norm/ERNIE-Layout-Pytorch through the unofficial PyTorch port "
                         "(src/layoutlmv3_pretraining/ernie_layout.py; needs the port on PYTHONPATH or ERNIE_LAYOUT_PYTORCH)")
    ap.add_argument("--extrapolation", action="store_true",
                    help="--family ernie-layout: the port's RoPE extrapolation model (set_config_for_extrapolation)")
    ap.add_argument("--extend_positions", action="store_true",
                    help="tile the pretrained 1D position embeddings to --max_length (Longformer-style copy)")
    ap.add_argument("--sdpa", action="store_true",
                    help="--family layoutlmv3: run attention through SDPA (same results, much less memory)")
    ap.add_argument("--attention", choices=["eager", "sdpa", "lut", "chunked", "flex"], default="eager",
                    help="--family layoutlmv3 attention, all exact: sdpa (shared bias), lut (sdpa with an fp16 bias "
                         "gathered from lookup tables: fastest, least memory on V100), chunked (sdpa over 512-query "
                         "blocks: near-flat memory, slower), flex (FlexAttention: flat memory; A100+, Triton has no "
                         "V100 tensor-core path). --sdpa is --attention sdpa")
    ap.add_argument("--gradient_checkpointing", action="store_true", help="recompute layer activations in backward")
    ap.add_argument("--position_mode", choices=["copy", "interpolate"], default="copy",
                    help="--extend_positions: repeat the pretrained positions (copy) or resample them linearly")
    ap.add_argument("--dynamic_padding", action="store_true",
                    help="pad each batch to its longest document instead of to --max_length (same results, less time "
                         "and memory for short documents; not with --long_docs window)")
    ap.add_argument("--max_length", type=int, default=512,
                    help="tokens per sequence; above 512 needs --extrapolation (ERNIE-Layout) or --extend_positions "
                         "(LayoutLMv3)")
    ap.add_argument("--eval_flex", action="store_true",
                    help="LayoutLMv3: after training, evaluate again with lut, chunked and flex attention and compare (fixed padding)")
    ap.add_argument("--ernie_images", choices=["paddle", "readme"], default="paddle",
                    help="ERNIE-Layout training image preprocessing: paddle (0-255, as PaddleNLP) or readme (the port "
                         "README's LayoutLMv3ImageProcessor defaults, which normalise the image twice)")
    ap.add_argument("--dump_docs", help="write each test document's gold and predicted tags (last seed) to this JSON")
    ap.add_argument("--dump_dir", help="write every seed's gold and predicted tags per test document to seed<N>.json here")
    ap.add_argument("--ernie_padding_side", choices=["left", "right"], default="left",
                    help="ERNIE-Layout tokenizer padding side: left (the port's default) or right (PaddleNLP)")
    ap.add_argument("--eval_both_images", action="store_true",
                    help="ERNIE-Layout: after training, evaluate with both image preprocessings")
    ap.add_argument("--tags", nargs="*", default=[], help="free-form tags for experiments/registry.jsonl")
    a = ap.parse_args()
    if a.sdpa and a.attention == "eager":
        a.attention = "sdpa"
    if a.max_length > 512 and not (a.extrapolation or a.extend_positions):
        ap.error("--max_length above 512 needs --extrapolation or --extend_positions")
    if a.dynamic_padding and a.long_docs == "window":
        ap.error("--dynamic_padding is for the truncate / extended-position settings (windows are 512 tokens)")
    if a.max_length != 512 and a.long_docs == "window":
        ap.error("--long_docs window uses 512-token windows")
    if a.extrapolation and a.family != "ernie-layout":
        ap.error("--extrapolation needs --family ernie-layout")
    if a.family == "lilt" and a.attention != "eager":
        ap.error("--attention variants are for LayoutLMv3; use --gradient_checkpointing with --family lilt")
    if a.long_docs == "window" and a.protocol == "legacy":
        ap.error("--long_docs window needs --protocol strict or paper (one label per word)")
    base_hp = PAPER if a.protocol == "paper" else DEFAULTS
    hp = {k: getattr(a, k) if getattr(a, k) is not None else v for k, v in base_hp[a.task].items()}
    out_dir = os.path.dirname(os.path.abspath(a.out)) if a.out else None
    with RunTracker(f"finetune_{a.task}", a, tags=a.tags) as tracker:
        tracker.config.update(task=a.task, model=a.model, seeds=a.seeds, protocol=a.protocol, micro_batch=a.micro_batch,
                              long_docs=a.long_docs, window_stride=a.window_stride if a.long_docs == "window" else None,
                              family=a.family, extrapolation=a.extrapolation, max_length=a.max_length,
                              extend_positions=a.extend_positions, sdpa=a.sdpa, attention=a.attention,
                              gradient_checkpointing=a.gradient_checkpointing, dynamic_padding=a.dynamic_padding,
                              position_mode=a.position_mode, **hp,
                              dataset={"funsd": "nielsr/funsd-layoutlmv3", "cord": "naver-clova-ix/cord-v2", "vrdu": VRDU_DIR}[a.task])
        tracker.outputs["results"] = os.path.abspath(a.out) if a.out else None
        res = finetune(a, hp, tracker)
        tracker.metrics.update({k: res[k] for k in ("f1", "mean", "std", "minutes")})
    if a.out:  # the full record next to the results file
        stem = os.path.splitext(os.path.basename(a.out))[0]
        write_json_atomic(os.path.join(out_dir, "records", f"{stem}.run_record.json"), tracker.record)


def finetune(a, hp, tracker):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = load_task(a.task)
    t0 = time.time()
    f1s, curves = [], {}
    for s in a.seeds:
        f1, curve = run(ds, a.model, s, device=device, eval_at=set(a.eval_at), paper=a.protocol != "legacy",
                        micro_batch=a.micro_batch, stride=a.window_stride if a.long_docs == "window" else None,
                        family=a.family, extrapolation=a.extrapolation, max_length=a.max_length,
                        extend_positions=a.extend_positions, sdpa=a.attention if a.attention != "eager" else False,
                        gradient_checkpointing=a.gradient_checkpointing, dynamic_padding=a.dynamic_padding,
                        position_mode=a.position_mode, eval_flex=a.eval_flex, ernie_images=a.ernie_images,
                        eval_both_images=a.eval_both_images, ernie_padding_side=a.ernie_padding_side,
                        dump_docs=a.dump_docs, dump_dir=a.dump_dir, **hp)
        f1s.append(f1)
        if curve:
            curves[s] = curve
            print(json.dumps({"seed": s, "curve": curve}), flush=True)
            for point in curve:  # W&B steps must increase, so the fine-tuning step is logged as a metric
                if "flex" in point:
                    tracker.log({"seed": s, **{f"attention/{name}/{k}": v for name, r in point["flex"].items()
                                               for k, v in r.items()}})
                    continue
                tracker.log({"seed": s, "finetune_step": point["step"],
                             **{f"curve/{k}": v for k, v in point.items() if k != "step" and v is not None}})
        tracker.log({"seed": s, f"{a.task}/f1": f1})
        tracker.metrics.setdefault("per_seed", {})[s] = round(f1s[-1], 4)
        print(json.dumps({"seed": s, "f1": round(f1s[-1], 4)}), flush=True)
    res = {"task": a.task, "model": a.model, "family": a.family, "extrapolation": a.extrapolation,
           "extend_positions": a.extend_positions, "max_length": a.max_length,
           "protocol": a.protocol, "long_docs": a.long_docs, **hp, "seeds": a.seeds, "f1": [round(f, 4) for f in f1s],
           "mean": round(float(np.mean(f1s)), 4),
           "std": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
           "minutes": round((time.time() - t0) / 60, 1)}
    if curves:
        res["curves"] = curves
    print(json.dumps(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
