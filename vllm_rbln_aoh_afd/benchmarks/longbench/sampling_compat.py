from functools import wraps


def install() -> None:
    from vllm.v1.sample.logits_processor.builtin import MinTokensLogitsProcessor

    original = MinTokensLogitsProcessor.apply
    if getattr(original, "_longbench_dtype_compat", False):
        return

    @wraps(original)
    def apply(self, logits):
        if self.min_toks and self.neg_inf_tensor.dtype != logits.dtype:
            self.neg_inf_tensor = self.neg_inf_tensor.to(dtype=logits.dtype)
        return original(self, logits)

    apply._longbench_dtype_compat = True
    MinTokensLogitsProcessor.apply = apply
