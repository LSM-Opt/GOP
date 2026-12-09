import atexit
import json
from functools import wraps
from pathlib import Path

_installation = None


def install(path: Path, mode: str) -> None:
    global _installation
    path = Path(path).resolve()
    if _installation is not None:
        if _installation != (path, mode):
            raise RuntimeError("Runtime evidence was already installed differently")
        return
    if mode not in ("full", "aoh", "streaming"):
        raise ValueError("Runtime evidence supports full, aoh and streaming modes")

    from vllm_rbln.v1.worker import rbln_model_runner as runner_module

    _installation = (path, mode)
    state = {
        "mode": mode,
        "cache_initializations": [],
    }

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def tensor_description(tensor):
        return {
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
        }

    runner_class = runner_module.RBLNModelRunner
    original_initialize = runner_class.initialize_kv_cache_tensors

    @wraps(original_initialize)
    def observe_caches(self, *args, **kwargs):
        result = original_initialize(self, *args, **kwargs)
        layers = []
        for name, layer in self.compilation_config.static_forward_context.items():
            impl = getattr(layer, "impl", None)
            if impl is None:
                continue
            config = getattr(impl, "duo_attention_config", None)
            layer_index = layer.layer_index
            groups = getattr(impl, "head_kv_caches", [])
            full_cache = result.get(name) if isinstance(result, dict) else None
            layers.append(
                {
                    "name": name,
                    "layer_index": layer_index,
                    "original_retrieval_heads": (
                        list(config.retrieval_heads_for_layer(layer_index))
                        if config is not None
                        else None
                    ),
                    "original_kv_head_order": getattr(impl, "duo_head_order", None),
                    "current_retrieval_heads": getattr(
                        impl, "duo_retrieval_heads", None
                    ),
                    "group_caches": [tensor_description(t) for t in groups],
                    "full_cache": (
                        tensor_description(full_cache)
                        if full_cache is not None
                        else None
                    ),
                }
            )
        state["cache_initializations"].append({"layers": layers})
        save()
        return result

    runner_class.initialize_kv_cache_tensors = observe_caches

    atexit.register(save)
    save()
