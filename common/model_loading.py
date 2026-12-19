from __future__ import annotations

from __future__ import annotations

import os
import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM
from common.backbones import is_gemma4, require_runtime


_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}


def _model_size_billions(model_id: str) -> float | None:
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*b(?:\b|[-_/])", str(model_id).lower())
    if not matches:
        return None
    return float(matches[-1])


def should_load_in_4bit(model_id: str) -> bool:
    override = os.environ.get("NEWWORK_LOAD_IN_4BIT")
    if override is not None:
        normalized = override.strip().lower()
        if normalized in _TRUE_VALUES:
            return True
        if normalized in _FALSE_VALUES:
            return False
        raise ValueError(
            "NEWWORK_LOAD_IN_4BIT must be one of "
            f"{sorted(_TRUE_VALUES | _FALSE_VALUES)}"
        )

    size_b = _model_size_billions(model_id)
    if size_b is not None and size_b <= 3.0:
        return False
    return True


def resolve_device_map(default: str | dict[str, Any] | None = "auto"):
    device_map = os.environ.get("NEWWORK_DEVICE_MAP")
    if device_map is None:
        gpu_id = os.environ.get("NEWWORK_GPU_ID")
        if gpu_id:
            return {"": f"cuda:{gpu_id.strip()}"}
        return default

    normalized = device_map.strip().lower()
    if normalized in {"auto", "balanced", "balanced_low_0", "sequential"}:
        return normalized
    if normalized in {"none", "null"}:
        return None
    if normalized in {"single", "gpu", "cuda"}:
        return {"": os.environ.get("NEWWORK_DEVICE", "cuda:0")}
    if normalized == "cpu" or normalized.startswith("cuda:"):
        return {"": normalized}
    if normalized.isdigit():
        return {"": f"cuda:{normalized}"}

    raise ValueError(
        "NEWWORK_DEVICE_MAP must be one of auto, balanced, balanced_low_0, "
        "sequential, single, cpu, cuda:N, or a GPU index such as 0"
    )


def _cuda_device_index(device: str | None) -> int | None:
    if device is None:
        return None
    normalized = device.strip().lower()
    if normalized.isdigit():
        return int(normalized)
    if normalized.startswith("cuda:") and normalized.split(":", 1)[1].isdigit():
        return int(normalized.split(":", 1)[1])
    return None


def configure_training_cuda_device_from_env() -> None:
    if not torch.cuda.is_available():
        return

    device_map = os.environ.get("NEWWORK_DEVICE_MAP")
    candidates = []
    if device_map is not None:
        normalized = device_map.strip().lower()
        if normalized in {"single", "gpu", "cuda"}:
            candidates.append(os.environ.get("NEWWORK_DEVICE"))
        elif normalized.isdigit() or normalized.startswith("cuda:"):
            candidates.append(normalized)
    candidates.append(os.environ.get("NEWWORK_GPU_ID"))

    for candidate in candidates:
        index = _cuda_device_index(candidate)
        if index is not None:
            torch.cuda.set_device(index)
            print(f"Using CUDA device cuda:{index} for 4-bit training")
            return


def default_training_device_map():
    if torch.cuda.is_available():
        return {"": torch.cuda.current_device()}
    return {"": "cpu"}


def resolve_training_device_map():
    # torchrun launches one quantized model replica per local GPU. Bind before
    # loading the model, including when an earlier shell set single-GPU options.
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if local_rank >= 0:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed quantized training requires CUDA")
        torch.cuda.set_device(local_rank)
        return {"": local_rank}
    configure_training_cuda_device_from_env()

    device_map = os.environ.get("NEWWORK_DEVICE_MAP")
    if device_map is not None:
        normalized = device_map.strip().lower()
        if normalized in {"auto", "balanced", "balanced_low_0", "sequential"}:
            return normalized
        if normalized in {"none", "null"}:
            return None

    return default_training_device_map()


def load_causal_lm(
    model_id: str,
    *,
    quantization_config: Any | None = None,
    torch_dtype: torch.dtype = torch.float16,
    device_map: str | dict[str, Any] | None = None,
    **kwargs: Any,
):
    resolved_device_map = resolve_device_map() if device_map is None else device_map
    model_class = AutoModelForCausalLM
    if is_gemma4(model_id):
        require_runtime(model_id)
        from transformers import Gemma4ForCausalLM
        model_class = Gemma4ForCausalLM
    if quantization_config is not None and should_load_in_4bit(model_id):
        print(f"Loading 4-bit base model: {model_id} on device_map={resolved_device_map}")
        model = model_class.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            device_map=resolved_device_map,
            **kwargs,
        )
        if is_gemma4(model_id):
            from common.backbone_embeddings import install_gemma_identity_hook
            install_gemma_identity_hook(model)
        return model

    print(f"Loading {torch_dtype} base model: {model_id} on device_map={resolved_device_map}")
    model = model_class.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=resolved_device_map,
        **kwargs,
    )
    if is_gemma4(model_id):
        from common.backbone_embeddings import install_gemma_identity_hook
        install_gemma_identity_hook(model)
    return model
