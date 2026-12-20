"""CPU regression check for native reForge. Set REFORGE_ROOT to a reForge checkout."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn


def init_weights(model):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim > 1:
                param.normal_(0, 0.04)
            elif 'weight' in name:
                param.fill_(1.)
            else:
                param.zero_()
    return model.eval()


def check(model, tokenizer, key, x, context_tokens):
    from scripts.daam.text_adapter import resolve_text_engine
    from scripts.daam.trace import trace
    from scripts.daam.utils import PromptAnalyzer

    prompt = "a red cat and a blue dog"
    model = init_weights(model)
    sd = SimpleNamespace(forge_objects=SimpleNamespace(
        unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=model)),
        clip=SimpleNamespace(tokenizer=tokenizer),
    ))
    analyzer = PromptAnalyzer(resolve_text_engine(sd), prompt)
    assert analyzer.tokens == [t[0] for t in tokenizer.tokenize_with_weights(prompt)[key][0]]
    idx, _ = analyzer.calc_word_indecies("cat")
    assert idx == ([3] if key == 't5xxl' else [5]), idx
    assert not analyzer.calc_word_indecies("user")[0]
    assert not analyzer.calc_word_indecies("assistant")[0]
    mixed = analyzer.create("A Red Cat sitting on a mat")
    assert mixed.calc_word_indecies("Cat")[0] == mixed.calc_word_indecies("cat")[0] != []
    assert mixed.calc_word_indecies("RED CAT")[0]
    if key == "qwen35_9b":
        roles = analyzer.create("user greets an assistant")
        assert roles.calc_word_indecies("user")[0] == [3]
        assert len(roles.calc_word_indecies("assistant")[0]) == 1
        custom = analyzer.create("<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\na dog<|im_end|>")
        assert not custom.calc_word_indecies("dog")[0]
    context = torch.randn(2, context_tokens or len(analyzer.tokens), 64)
    opt = {"cond_or_uncond": [0, 1]}

    def forward():
        return model(x, torch.tensor([0.5, 0.5]), context, transformer_options=opt.copy())

    expected = forward()
    assert 'forward' not in vars(model)
    with trace(sd, 224, 288, analyzer.context_size, token_indices=idx) as tr:
        assert torch.equal(expected, forward())
        for mode in ("cond", "uncond"):
            hm = tr.compute_global_heat_map(analyzer, prompt, batch_index=0, guidance_mode=mode)
            assert hm is not None
            heat = hm.compute_word_heat_map("cat")
            assert heat is not None and torch.isfinite(heat).all() and heat.std() > 0
    assert torch.equal(expected, forward()) and len(tr.all_heat_maps) == 1
    assert 'forward' not in vars(model)
    for layer in getattr(model, 'layers', []):
        assert 'forward' not in vars(layer)
    for layer in getattr(model, 'blocks', []):
        assert 'compute_attention' not in vars(layer.cross_attn)
    if key == "qwen35_9b":
        from comfy.ldm.moss_image import model as moss_impl
        with patch.object(moss_impl, "AttentionTensorContainer", lambda tensor: tensor):
            plain = forward()
            with trace(sd, 224, 288, analyzer.context_size, token_indices=idx) as tr:
                assert torch.equal(plain, forward())
                assert tr.compute_global_heat_map(analyzer, prompt, batch_index=0) is not None
            print("PASS plain tensors")
        for wrap in ((True, True), (False, True)):
            opt["seamless_tiling"] = wrap
            expected = forward()
            with trace(sd, 224, 288, analyzer.context_size, token_indices=idx) as tr:
                torch.testing.assert_close(expected, forward(), rtol=0, atol=0)
                for mode in ("cond", "uncond"):
                    hm = tr.compute_global_heat_map(analyzer, prompt, batch_index=0, guidance_mode=mode)
                    assert hm is not None
                    heat = hm.compute_word_heat_map("cat")
                    assert torch.isfinite(heat).all() and heat.std() > 0
            assert "forward" not in vars(model)
            print("PASS seamless", wrap)
    print("PASS", type(model).__name__, key, idx)


@torch.inference_mode()
def run():
    from comfy.ldm.anima import model as anima
    from comfy.ldm.moss_image.model import MOSSImage
    from comfy.text_encoders.anima import AnimaTokenizer
    from comfy.text_encoders.moss_image import MOSSImageTokenizer
    import comfy.ops

    torch.manual_seed(113)
    ops = comfy.ops.disable_weight_init
    # The diffusion model receives an already encoded context.
    with patch.object(anima, "LLMAdapter", lambda *a, **kw: nn.Identity()):
        model = anima.Anima(
            max_img_h=240, max_img_w=240, max_frames=128, in_channels=16, out_channels=16,
            patch_spatial=2, patch_temporal=1, concat_padding_mask=True, model_channels=128,
            num_blocks=1, num_heads=2, mlp_ratio=2., crossattn_emb_channels=64, pos_emb_cls="rope3d",
            pos_emb_learnable=True, pos_emb_interpolation="crop", use_adaln_lora=True, adaln_lora_dim=32,
            rope_h_extrapolation_ratio=4., rope_w_extrapolation_ratio=4.,
            device="cpu", dtype=torch.float32, operations=ops,
        )
    check(model, AnimaTokenizer(), "t5xxl", torch.randn(2, 16, 1, 28, 36), 512)
    tokenizer = MOSSImageTokenizer()
    for fused in (False, True):
        model = MOSSImage(
            dim=128, ffn_dim=256, num_heads=2, num_layers=2, text_dim=64, latent_channels=16,
            fused_qkv=fused, dtype=torch.float32, device="cpu", operations=ops,
        )
        check(model, tokenizer, "qwen35_9b", torch.randn(2, 16, 7, 9), None)


if __name__ == "__main__":
    root = Path(os.environ["REFORGE_ROOT"]).resolve()
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(root)]
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(root / "launch.py"), "--always-cpu", "--skip-prepare-environment",
                    "--no-download-sd-model", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        run()
