from __future__ import annotations
from typing import List, Generic, TypeVar, Any
import functools
import itertools
from typing import Optional

import torch.nn as nn

try:
    from ldm.modules.diffusionmodules.openaimodel import UNetModel
    from ldm.modules.attention import CrossAttention
except ImportError:
    try:
        from comfy.ldm.modules.attention import CrossAttention
    except ImportError:
        from backend.nn.unet import CrossAttention
    UNetModel = Any


__all__ = [
    'ObjectHooker',
    'ModuleLocator',
    'AggregateHooker',
    'UNetCrossAttentionLocator',
    'AnimaCrossAttentionLocator',
    'get_trace_layer_labels',
    'is_anima_diffusion_model',
]


ModuleType = TypeVar('ModuleType')
ModuleListType = TypeVar('ModuleListType', bound=List)


class ModuleLocator(Generic[ModuleType]):
    def locate(self, model: nn.Module) -> List[ModuleType]:
        raise NotImplementedError


class ObjectHooker(Generic[ModuleType]):
    def __init__(self, module: ModuleType):
        self.module: ModuleType = module
        self.hooked = False
        self.old_state: dict[str, Any] = dict()

    def __enter__(self):
        self.hook()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unhook()

    def hook(self):
        if self.hooked:
            raise RuntimeError('Already hooked module')

        self.old_state = dict()
        self.hooked = True
        self._hook_impl()

        return self

    def unhook(self):
        if not self.hooked:
            raise RuntimeError('Module is not hooked')

        for k, v in self.old_state.items():
            if k.startswith('old_fn_'):
                name = k[7:]
                if self.old_state.get(f'owned_{name}', True):
                    setattr(self.module, name, v)
                elif name in vars(self.module):
                    delattr(self.module, name)

        self.hooked = False
        self._unhook_impl()

        return self

    def monkey_patch(self, fn_name, fn):
        # Restore inherited methods by removing the instance override. Layer
        # tracers may nest, in which case the previous override must survive.
        self.old_state[f'owned_{fn_name}'] = fn_name in vars(self.module)
        self.old_state[f'old_fn_{fn_name}'] = getattr(self.module, fn_name)
        setattr(self.module, fn_name, functools.partial(fn, self.module))

    def monkey_super(self, fn_name, *args, **kwargs):
        return self.old_state[f'old_fn_{fn_name}'](*args, **kwargs)

    def _hook_impl(self):
        raise NotImplementedError

    def _unhook_impl(self):
        pass


class AggregateHooker(ObjectHooker[ModuleListType]):
    def _hook_impl(self):
        for h in self.module:
            h.hook()

    def _unhook_impl(self):
        for h in reversed(self.module):
            if h.hooked:
                h.unhook()


class UNetCrossAttentionLocator(ModuleLocator[CrossAttention]):
    def locate(self, model: UNetModel, layer_idx: Optional[int] = None) -> List[CrossAttention]:
        """
        Locate all cross-attention modules in a UNetModel.

        Args:
            model (`UNetModel`): The model to locate the cross-attention modules in.

        Returns:
            `List[CrossAttention]`: The list of cross-attention modules.
        """
        blocks = []

        if not all(hasattr(model, attr) for attr in ("input_blocks", "middle_block", "output_blocks")):
            return blocks
        
        for i, unet_block in enumerate(itertools.chain(model.input_blocks, [model.middle_block], model.output_blocks)):
            if layer_idx is None or i == layer_idx:
                for module in unet_block.modules():
                    if module.__class__.__name__ == "SpatialTransformer":
                        spatial_transformer = module
                        for basic_transformer_block in spatial_transformer.transformer_blocks:
                            blocks.append(basic_transformer_block.attn2)
                            

        return blocks


def is_anima_diffusion_model(model: nn.Module) -> bool:
    """Detect Forge's Anima/Cosmos DiT without importing Forge internals."""

    blocks = getattr(model, "blocks", None)
    if not isinstance(blocks, (nn.ModuleList, list, tuple)) or len(blocks) == 0:
        return False

    cross_attn = getattr(blocks[0], "cross_attn", None)
    return cross_attn is not None and all(
        hasattr(cross_attn, attr)
        for attr in ("q_proj", "k_proj", "v_proj", "compute_attention", "n_heads", "head_dim")
    )


class AnimaCrossAttentionLocator(ModuleLocator[nn.Module]):
    def locate(self, model: nn.Module, layer_idx: Optional[int] = None) -> List[nn.Module]:
        if not is_anima_diffusion_model(model):
            return []

        blocks = list(model.blocks)
        if layer_idx is not None:
            if layer_idx < 0 or layer_idx >= len(blocks):
                return []
            blocks = [blocks[layer_idx]]

        return [block.cross_attn for block in blocks]


def is_moss_model(model):
    return type(model).__name__ == "MOSSImage" and hasattr(model, "layers") and hasattr(model, "video_embedder")


def get_trace_layer_labels(model: nn.Module) -> list[str]:
    if is_moss_model(model):
        return [f"BLK{i:02d}" for i in range(len(model.layers))]

    if is_anima_diffusion_model(model):
        return [f"BLK{i:02d}" for i in range(len(model.blocks))]

    if not all(hasattr(model, attr) for attr in ("input_blocks", "middle_block", "output_blocks")):
        return []

    num_input = len(model.input_blocks)
    num_output = len(model.output_blocks)
    has_middle = 1 if model.middle_block is not None else 0
    return (
        [f"IN{i:02d}" for i in range(num_input)]
        + (["MID"] if has_middle else [])
        + [f"OUT{i:02d}" for i in range(num_output)]
    )
