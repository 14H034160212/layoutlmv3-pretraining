"""CPU tests: python -m pytest test_long_documents.py"""

import copy
import json

import pytest
import torch
from transformers import LayoutLMv3Config, LayoutLMv3ForTokenClassification

from long_documents import checkpoint_encoder_layers, extend_position_embeddings, use_lut_attention


def tiny_model(seed=0):
    torch.manual_seed(seed)
    config = LayoutLMv3Config(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                              intermediate_size=64, max_position_embeddings=66, input_size=64, patch_size=16,
                              max_2d_position_embeddings=1024, coordinate_size=6, shape_size=4, num_labels=5,
                              rel_pos_bins=32, max_rel_pos=128, max_rel_2d_pos=256, rel_2d_pos_bins=64)
    return LayoutLMv3ForTokenClassification(config).eval()


def batch(b=2, t=48, pad=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randint(0, 900, (b, t, 1), generator=g)
    y0 = torch.randint(0, 900, (b, t, 1), generator=g)
    mask = torch.ones(b, t, dtype=torch.long)
    mask[1, t - pad:] = 0
    return dict(input_ids=torch.randint(5, 100, (b, t), generator=g), bbox=torch.cat([x0, y0, x0 + 60, y0 + 20], -1),
                attention_mask=mask, pixel_values=torch.randn(b, 3, 64, 64, generator=g))


@pytest.mark.parametrize("pad", [0, 10])
def test_lut_attention_matches_eager(pad):
    eager = tiny_model()
    lut = use_lut_attention(copy.deepcopy(eager))
    inputs = batch(pad=pad)
    with torch.no_grad():
        expected, got = eager(**inputs).logits, lut(**inputs).logits
    keep = inputs["attention_mask"].bool()
    torch.testing.assert_close(got[keep], expected[keep], rtol=1e-4, atol=1e-5)


def test_extending_positions_keeps_short_inputs_unchanged():
    model = tiny_model()
    inputs = batch(t=40)
    with torch.no_grad():
        before = model(**inputs).logits
    extend_position_embeddings(model, 256)
    emb = model.layoutlmv3.embeddings.position_embeddings
    assert emb.num_embeddings == 256 + emb.padding_idx + 1 == model.config.max_position_embeddings
    learned = emb.weight[emb.padding_idx + 1:]
    torch.testing.assert_close(learned[64:128], learned[:64], rtol=0, atol=0)   # tiled
    with torch.no_grad():
        torch.testing.assert_close(model(**inputs).logits, before, rtol=0, atol=0)


def test_long_input_trains_with_both_changes():
    model = use_lut_attention(extend_position_embeddings(tiny_model(), 256)).train()
    inputs = batch(t=200)
    labels = torch.randint(0, 5, inputs["input_ids"].shape)
    loss = model(**inputs, labels=labels).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert model.layoutlmv3.embeddings.position_embeddings.weight.grad[150].abs().sum() > 0


@pytest.mark.parametrize("same_inputs", [True, False])
def test_reloading_weights_refreshes_the_bias_cache(same_inputs):
    """After an inference pass, load_state_dict with different relative position biases into the same model must
    change the next output, matching transformers' attention with the new weights."""
    lut = use_lut_attention(tiny_model(seed=0))
    inputs = batch(pad=10)
    with torch.no_grad():
        before = lut(**inputs).logits
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():   # the same encoder except for new, large relative position biases
        state = lut.state_dict()
        for name, value in state.items():
            if "rel_pos" in name:
                state[name] = 2 * torch.randn(value.shape, generator=g)
        lut.load_state_dict(state)
        eager = tiny_model(seed=0)
        eager.load_state_dict(state)
        expected = eager(**inputs).logits
        got = lut(**(inputs if same_inputs else {k: v.clone() for k, v in inputs.items()})).logits
    assert (expected - before).abs().max() > 1e-4   # the new biases do change the output
    keep = inputs["attention_mask"].bool()
    torch.testing.assert_close(got[keep], expected[keep], rtol=1e-4, atol=1e-5)


def test_model_created_in_inference_mode():
    """Weights created under torch.inference_mode() have no version counter; updates to them must still be seen."""
    with torch.inference_mode():
        eager, lut = tiny_model(), use_lut_attention(tiny_model())
        inputs = batch()
        keep = inputs["attention_mask"].bool()
        torch.testing.assert_close(lut(**inputs).logits[keep], eager(**inputs).logits[keep], rtol=1e-4, atol=1e-5)
        for model in (eager, lut):
            for name, p in model.named_parameters():
                if "rel_pos" in name:
                    p.mul_(0).add_(torch.arange(p.numel()).view_as(p) % 7)
        torch.testing.assert_close(lut(**inputs).logits[keep], eager(**inputs).logits[keep], rtol=1e-4, atol=1e-5)


def test_checkpointed_layers_keep_loss_and_gradients():
    plain = use_lut_attention(tiny_model())
    ckpt = checkpoint_encoder_layers(copy.deepcopy(plain))
    inputs = batch()
    labels = torch.randint(0, 5, inputs["input_ids"].shape)
    grads = []
    for model in (plain, ckpt):
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        model.train()
        model(**inputs, labels=labels).loss.backward()
        grads.append({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name], grads[0][name])


def tiny_processor(path):
    """A LayoutLMv3 processor whose vocabulary is single characters, so no download is needed."""
    from transformers import LayoutLMv3ImageProcessor, LayoutLMv3Processor, LayoutLMv3TokenizerFast
    chars = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "Ġ", *"abcdefghijklmnopqrstuvwxyz"]
    (path / "vocab.json").write_text(json.dumps({c: i for i, c in enumerate(chars)}))
    (path / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = LayoutLMv3TokenizerFast(str(path / "vocab.json"), str(path / "merges.txt"), model_max_length=64)
    return LayoutLMv3Processor(LayoutLMv3ImageProcessor(apply_ocr=False, size={"height": 64, "width": 64}), tokenizer)


def test_finetune_saves_a_model_that_reads_whole_pages(tmp_path, monkeypatch):
    """finetune.py runs with gradient checkpointing, and the saved processor no longer cuts at the old length when only
    truncation=True is passed."""
    import finetune
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Image as ImageFeature, Sequence, Value
    from PIL import Image
    from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

    (tmp_path / "base").mkdir()
    processor = tiny_processor(tmp_path / "base")
    processor.save_pretrained(tmp_path / "base")
    tiny_model().layoutlmv3.save_pretrained(tmp_path / "base")
    words = ["a"] * 70 + ["z"]
    page = dict(tokens=words, bboxes=[[10, 10, 60, 30]] * 71, ner_tags=[0] * 70 + [1], image=Image.new("RGB", (64, 64)))
    features = Features(tokens=Sequence(Value("string")), bboxes=Sequence(Sequence(Value("int64"))),
                        ner_tags=Sequence(ClassLabel(names=["O", "B-TOTAL"])), image=ImageFeature())
    split = Dataset.from_list([page] * 3, features=features)
    DatasetDict(train=split, test=split).save_to_disk(tmp_path / "data")
    monkeypatch.setattr("sys.argv", ["finetune.py", "--data", str(tmp_path / "data"), "--model", str(tmp_path / "base"),
                                     "--max_length", "200", "--steps", "2", "--seeds", "1", "--eval_batch_size", "1",
                                     "--gradient_checkpointing", "--output_dir", str(tmp_path / "out")])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    finetune.main()

    model = LayoutLMv3ForTokenClassification.from_pretrained(tmp_path / "out")
    reloaded = LayoutLMv3Processor.from_pretrained(tmp_path / "out", apply_ocr=False)
    args = dict(boxes=page["bboxes"], truncation=True, return_tensors="pt")
    assert len(processor(page["image"], words, **args)["input_ids"][0]) == 64   # the original processor cuts the page
    inputs = reloaded(page["image"], words, **args)
    assert max(w for w in inputs.word_ids() if w is not None) == 70
    with torch.no_grad():
        logits = model(**inputs).logits
    assert logits.shape[1] == inputs["input_ids"].shape[1] and model.config.max_position_embeddings == 202
