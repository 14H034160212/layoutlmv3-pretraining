"""Memory-saving patches for long sequences give the same results as the original implementations."""

import copy

import pytest
import torch

from layoutlmv3_pretraining.long_docs import use_sdpa_attention


def tiny_layoutlmv3(hidden_size=96):
    from transformers import LayoutLMv3Config, LayoutLMv3Model

    torch.manual_seed(0)
    cfg = LayoutLMv3Config(num_hidden_layers=2, hidden_size=hidden_size, coordinate_size={96: 16, 128: 22}[hidden_size],
                           shape_size={96: 16, 128: 20}[hidden_size], num_attention_heads=4,
                           intermediate_size=128, visual_embed=False, hidden_dropout_prob=0.0,
                           attention_probs_dropout_prob=0.0)
    return LayoutLMv3Model(cfg)


def test_sdpa_attention_matches_eager_outputs_and_gradients():
    eager = tiny_layoutlmv3()
    sdpa = use_sdpa_attention(copy.deepcopy(eager))
    ids = torch.randint(5, 100, (2, 24))
    bbox = torch.randint(0, 500, (2, 24, 4))
    bbox[..., 2:] += bbox[..., :2]
    mask = torch.ones(2, 24, dtype=torch.long)
    mask[1, 15:] = 0                                            # padding in the second example
    outs = []
    for model in (eager, sdpa):
        model.train()                                           # dropout is 0, so train mode is deterministic
        out = model(input_ids=ids, bbox=bbox, attention_mask=mask).last_hidden_state
        (out * mask[..., None]).sum().backward()
        outs.append((out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}))
    (o1, g1), (o2, g2) = outs
    valid = mask.bool()
    assert torch.allclose(o1[valid], o2[valid], atol=1e-5, rtol=1e-4)
    assert g1.keys() == g2.keys()
    for name in g1:
        assert torch.allclose(g1[name], g2[name], atol=1e-5, rtol=1e-4), name


def test_checkpoint_encoder_layers_keeps_gradients():
    from layoutlmv3_pretraining.long_docs import checkpoint_encoder_layers

    plain = tiny_layoutlmv3()
    ckpt = checkpoint_encoder_layers(copy.deepcopy(plain))
    ids = torch.randint(5, 100, (2, 16))
    bbox = torch.randint(0, 500, (2, 16, 4))
    bbox[..., 2:] += bbox[..., :2]
    grads = []
    for model in (plain, ckpt):
        model.train()
        model(input_ids=ids, bbox=bbox).last_hidden_state.sum().backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        assert torch.allclose(grads[0][name], grads[1][name], atol=1e-6), name


def test_flex_attention_matches_eager_outputs_and_gradients():
    from layoutlmv3_pretraining.long_docs import use_flex_attention

    eager = tiny_layoutlmv3(hidden_size=128)                         # FlexAttention needs a power-of-2 head size
    flex = use_flex_attention(copy.deepcopy(eager), compile=False)   # eager FlexAttention runs on CPU
    ids = torch.randint(5, 100, (2, 24))
    bbox = torch.randint(0, 500, (2, 24, 4))
    bbox[..., 2:] += bbox[..., :2]
    mask = torch.ones(2, 24, dtype=torch.long)
    mask[1, 15:] = 0
    outs = []
    for model in (eager, flex):
        model.train()
        out = model(input_ids=ids, bbox=bbox, attention_mask=mask).last_hidden_state
        (out * mask[..., None]).sum().backward()
        outs.append((out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}))
    (o1, g1), (o2, g2) = outs
    valid = mask.bool()
    assert torch.allclose(o1[valid], o2[valid], atol=1e-5, rtol=1e-4)
    assert g1.keys() == g2.keys()            # the bias tables get no gradient in either (transformers#50636)
    for name in g1:
        assert torch.allclose(g1[name], g2[name], atol=1e-5, rtol=1e-4), name


def test_chunked_sdpa_attention_matches_eager_outputs_and_gradients():
    from layoutlmv3_pretraining.long_docs import use_chunked_sdpa_attention

    eager = tiny_layoutlmv3()
    chunked = use_chunked_sdpa_attention(copy.deepcopy(eager), chunk=7)   # 24 tokens -> 4 query blocks, the last short
    ids = torch.randint(5, 100, (2, 24))
    bbox = torch.randint(0, 500, (2, 24, 4))
    bbox[..., 2:] += bbox[..., :2]
    mask = torch.ones(2, 24, dtype=torch.long)
    mask[1, 15:] = 0
    outs = []
    for model in (eager, chunked):
        model.train()                                    # train mode exercises the per-block checkpointing
        out = model(input_ids=ids, bbox=bbox, attention_mask=mask).last_hidden_state
        (out * mask[..., None]).sum().backward()
        outs.append((out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}))
    (o1, g1), (o2, g2) = outs
    valid = mask.bool()
    assert torch.allclose(o1[valid], o2[valid], atol=1e-5, rtol=1e-4)
    assert g1.keys() == g2.keys()
    for name in g1:
        assert torch.allclose(g1[name], g2[name], atol=1e-5, rtol=1e-4), name
    chunked.eval()
    with torch.no_grad():                                # eval path (no checkpointing) gives the same outputs
        assert torch.allclose(chunked(input_ids=ids, bbox=bbox, attention_mask=mask).last_hidden_state[valid],
                              o1[valid], atol=1e-5, rtol=1e-4)


def test_lut_sdpa_attention_matches_eager_outputs_and_gradients():
    from layoutlmv3_pretraining.long_docs import use_lut_sdpa_attention

    eager = tiny_layoutlmv3()
    lut = use_lut_sdpa_attention(copy.deepcopy(eager))
    ids = torch.randint(5, 100, (2, 24))
    bbox = torch.randint(0, 500, (2, 24, 4))
    bbox[..., 2:] += bbox[..., :2]
    mask = torch.ones(2, 24, dtype=torch.long)
    mask[1, 15:] = 0
    outs = []
    for model in (eager, lut):
        model.train()
        out = model(input_ids=ids, bbox=bbox, attention_mask=mask).last_hidden_state
        (out * mask[..., None]).sum().backward()
        outs.append((out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}))
    (o1, g1), (o2, g2) = outs
    valid = mask.bool()
    assert torch.allclose(o1[valid], o2[valid], atol=1e-5, rtol=1e-4)
    assert g1.keys() == g2.keys()
    for name in g1:
        assert torch.allclose(g1[name], g2[name], atol=1e-5, rtol=1e-4), name
    with torch.no_grad():                                # a second, different input rebuilds the bias
        bbox2 = bbox.flip(1)
        lut.eval(); eager.eval()
        assert torch.allclose(lut(input_ids=ids, bbox=bbox2, attention_mask=mask).last_hidden_state[valid],
                              eager(input_ids=ids, bbox=bbox2, attention_mask=mask).last_hidden_state[valid],
                              atol=1e-5, rtol=1e-4)


def _lut_patches():
    from layoutlmv3_pretraining import long_docs

    return {"lut": long_docs.use_lut_sdpa_attention,
            "chunked": lambda m: long_docs.use_chunked_sdpa_attention(m, chunk=7),
            "flex": lambda m: long_docs.use_flex_attention(m, compile=False)}


@pytest.mark.parametrize("variant", ["lut", "chunked", "flex"])
@pytest.mark.parametrize("inference_mode", [False, True])
def test_changed_bias_weights_are_used_by_the_next_forward(variant, inference_mode):
    """The per-distance tables are cached; load_state_dict with other relative position biases must rebuild them, also
    for a model created under torch.inference_mode(), whose weights have no version counter."""
    with torch.inference_mode(inference_mode), torch.no_grad():
        eager = tiny_layoutlmv3(128).eval()   # FlexAttention needs a power-of-two head size
        patched = _lut_patches()[variant](tiny_layoutlmv3(128).eval())
        ids = torch.randint(5, 100, (1, 24))
        xy = torch.randint(0, 500, (1, 24, 2))
        inputs = dict(input_ids=ids, bbox=torch.cat([xy, xy + 40], -1), attention_mask=torch.ones_like(ids))
        before = patched(**inputs).last_hidden_state
        torch.testing.assert_close(before, eager(**inputs).last_hidden_state, atol=1e-5, rtol=1e-4)
        state = {k: 2 * torch.randn_like(v) if "rel_pos" in k else v.clone() for k, v in eager.state_dict().items()}
        eager.load_state_dict(state)
        patched.load_state_dict(state)
        expected = eager(**inputs).last_hidden_state
        assert (expected - before).abs().max() > 1e-3
        torch.testing.assert_close(patched(**inputs).last_hidden_state, expected, atol=1e-5, rtol=1e-4)
