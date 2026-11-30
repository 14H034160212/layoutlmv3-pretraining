"""Qwen3.5 token-classification tagger on headerless table chunks (year-swap charities data).

For each page with a year-header band and value rows below it, a cut chunk keeps only the words below the header
(as build_headerless_cuts.py, k=0) on a white page. The chunk is given to the tagger in one of three ways:
  alone   the chunk only (the header is not available);
  pages   two images in one sequence: the part of the source page above the cut (header included, none of the
          chunk's values), then the chunk; the words of both, in that order;
  prefix  the chunk image; the header-band words (gold header tags) as a text prefix before the chunk's words.
Only the chunk's words are scored. Training uses the full training pages plus the training chunks in the same mode.
"""
import argparse
import json
import time

import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from PIL import Image
from seqeval.metrics import f1_score
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, get_linear_schedule_with_warmup

from train_tokcls_nnauto import TokCls


class MultiEncoder:
    """Like train_tokcls_nnauto.Encoder, for one or more images followed by the words."""

    def __init__(self, processor, max_text_tokens):
        self.p, self.tok, self.max_text = processor, processor.tokenizer, max_text_tokens
        self.pad = "<|vision_start|><|image_pad|><|vision_end|>"

    def __call__(self, images, words, tags=None):
        enc = self.p(text=self.pad * len(images), images=images, return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        pieces = self.tok([" " + w for w in words], add_special_tokens=False)["input_ids"]
        text_ids, first = [], []
        for p in pieces:
            if len(text_ids) + len(p) > self.max_text:
                break
            first.append(len(text_ids)); text_ids += p
        n = len(first)
        off = len(ids)
        ids = ids + text_ids
        out = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
               "pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"]}
        if "mm_token_type_ids" in enc:
            mm = enc["mm_token_type_ids"][0]
            out["mm_token_type_ids"] = torch.cat([mm, torch.zeros(len(ids) - len(mm), dtype=mm.dtype)])[None]
        lab = torch.tensor(tags[:n]) if tags is not None else None
        return out, torch.tensor([off + f for f in first]), lab, n


def cut_examples(ds, names, mode, value_substr):
    """One example per page with a header band and >= 2 value lines below it:
    dict(images, words, tags, score_from, swapped)."""
    hdr = names.index("B-TABLE_HEADER")
    li = {i for i, n in enumerate(names) if value_substr in n}
    out = []
    for ex in ds:
        words, boxes, tags = ex["tokens"], ex["bboxes"], ex["ner_tags"]
        hi = [j for j, x in enumerate(tags) if x == hdr]
        if not hi:
            continue
        last_y = max(boxes[j][1] for j in hi)
        band = [j for j in hi if boxes[j][1] >= last_y - 40]
        bottom = max(boxes[j][3] for j in band)
        tops = sorted({boxes[j][1] for j, x in enumerate(tags) if x in li and boxes[j][1] > bottom})
        lines = []
        for y in tops:
            if not lines or y - lines[-1] > 5:
                lines.append(y)
        if len(lines) < 2:
            continue
        cut = bottom + 1
        keep = [j for j, b in enumerate(boxes) if b[1] >= cut]
        if not any(tags[j] in li for j in keep):
            continue
        img = ex["image"].convert("RGB")
        W, H = img.size
        px = int(cut / 1000 * H)
        chunk = Image.new("RGB", (W, H), "white")
        chunk.paste(img.crop((0, px, W, H)), (0, 0))
        cw, ct = [words[j] for j in keep], [tags[j] for j in keep]
        if mode == "alone":
            e = dict(images=[chunk], words=cw, tags=ct, score_from=0)
        elif mode == "pages":
            above = [j for j, b in enumerate(boxes) if b[1] < cut]
            top = Image.new("RGB", (W, H), "white")
            top.paste(img.crop((0, 0, W, px)), (0, 0))
            e = dict(images=[top, chunk], words=[words[j] for j in above] + cw,
                     tags=[tags[j] for j in above] + ct, score_from=len(above))
        else:  # prefix: the header band's words, in reading order
            hb = sorted(band, key=lambda j: (boxes[j][1], boxes[j][0]))
            e = dict(images=[chunk], words=[words[j] for j in hb] + cw, tags=[hdr] * len(hb) + ct, score_from=len(hb))
        e["swapped"] = ex.get("swapped", 0)
        out.append(e)
    return out


def swap_counts(gold, pred, names, acc, key):
    for gt, pt in zip(gold, pred):
        na = names[gt]
        if na.startswith("B-") and ("CURRENT" in na or "PREVIOUS" in na):
            x = acc.setdefault(key, [0, 0]); x[1] += 1
            x[0] += names[pt][2:] == na[2:].replace("CURRENT", "#").replace("PREVIOUS", "CURRENT").replace("#", "PREVIOUS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data", default="/data/qbao775/datasets/realkie/charities_swap_hdr_hf")
    ap.add_argument("--mode", choices=["alone", "pages", "prefix"], required=True)
    ap.add_argument("--value_substr", default="YEAR_END")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_text_tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    ds = load_from_disk(a.data)
    names = ds["train"].features["ner_tags"].feature.names
    processor = AutoProcessor.from_pretrained(a.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|out_proj)$")
    model = get_peft_model(model, lcfg)
    lm = model.base_model.model.model.language_model
    if hasattr(lm, "gradient_checkpointing_enable"):
        lm.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    net = TokCls(model.base_model.model, len(names)).to("cuda:0")
    enc = MultiEncoder(processor, a.max_text_tokens)

    train = [dict(images=[ex["image"].convert("RGB")], words=ex["tokens"], tags=ex["ner_tags"]) for ex in ds["train"]]
    train_cuts = cut_examples(ds["train"], names, a.mode, a.value_substr)
    train += train_cuts
    test_cuts = cut_examples(ds["test"], names, a.mode, a.value_substr)
    print(f"train items {len(train)} (cuts {len(train_cuts)}), test cuts {len(test_cuts)}", flush=True)

    opt = torch.optim.AdamW([{"params": [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("head")], "lr": a.lr},
                             {"params": net.head.parameters(), "lr": a.head_lr}], weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * a.steps), a.steps)
    g = torch.Generator().manual_seed(a.seed)
    order, k, step, t0, losses = torch.randperm(len(train), generator=g).tolist(), 0, 0, time.time(), []
    net.train()
    while step < a.steps:
        for _ in range(a.accum):
            if k >= len(order):
                order, k = torch.randperm(len(train), generator=g).tolist(), 0
            it = train[order[k]]; k += 1
            inp, pos, lab, n = enc(it["images"], it["words"], it["tags"])
            if n == 0:
                continue
            inp = {kk: v.to("cuda:0") for kk, v in inp.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(inp, pos.to("cuda:0"))
            loss = torch.nn.functional.cross_entropy(logits, lab.to("cuda:0")) / a.accum
            loss.backward(); losses.append(loss.item() * a.accum)
        torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step(); opt.zero_grad(); step += 1
        if step % 100 == 0:
            print(f"step {step} loss {sum(losses[-100:])/len(losses[-100:]):.4f} {time.time()-t0:.0f}s "
                  f"mem {torch.cuda.max_memory_allocated()/2**30:.1f}G", flush=True)
    train_min = (time.time() - t0) / 60

    net.eval()
    vf = lambda s: [x if a.value_substr in x else "O" for x in s]  # noqa: E731
    res = {"args": vars(a), "train_minutes": round(train_min, 1), "train_cuts": len(train_cuts)}
    with torch.no_grad():
        # full test pages (header visible)
        yt, yp, sw = [], [], {}
        for ex in ds["test"]:
            inp, pos, _, n = enc([ex["image"].convert("RGB")], ex["tokens"])
            inp = {kk: v.to("cuda:0") for kk, v in inp.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(inp, pos.to("cuda:0")).argmax(-1).tolist() if n else []
            pred += [0] * (len(ex["tokens"]) - n)
            yt.append(vf([names[t] for t in ex["ner_tags"]])); yp.append(vf([names[t] for t in pred]))
            swap_counts(ex["ner_tags"], pred, names, sw, "swapped" if ex["swapped"] else "unswapped")
        res["full_value_f1"] = round(f1_score(yt, yp), 4)
        res |= {f"full_year_swap_{kk}": round(x / y, 4) for kk, (x, y) in sorted(sw.items()) if y}
        # cut chunks, scored on the chunk's words only
        yt, yp, sw = [], [], {}
        for it in test_cuts:
            inp, pos, _, n = enc(it["images"], it["words"])
            inp = {kk: v.to("cuda:0") for kk, v in inp.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(inp, pos.to("cuda:0")).argmax(-1).tolist() if n else []
            pred += [0] * (len(it["words"]) - n)
            s0 = it["score_from"]
            gold, p = it["tags"][s0:], pred[s0:]
            yt.append(vf([names[t] for t in gold])); yp.append(vf([names[t] for t in p]))
            swap_counts(gold, p, names, sw, "swapped" if it["swapped"] else "unswapped")
        res["cut_pages"] = len(test_cuts)
        res["cut_value_f1"] = round(f1_score(yt, yp), 4)
        res |= {f"cut_year_swap_{kk}": round(x / y, 4) for kk, (x, y) in sorted(sw.items()) if y}
    res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    print(json.dumps(res), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
