from unittest.mock import patch

import torch


class CPUSelectedRouter:
    def __init__(self, ffn):
        if getattr(ffn, "tp_size", 1) != 1 or ffn.experts.expert_map is not None:
            raise ValueError("CPU routing requires TP1 and unsharded experts")
        self.weight = ffn.gate.weight.detach().float().clone()
        self.top_k = ffn.experts.top_k
        self.renormalize = ffn.experts.renormalize

    def inputs(self, hidden):
        logits = torch.nn.functional.linear(hidden.float(), self.weight)
        probabilities = logits.softmax(-1)
        (selected, indices) = probabilities.topk(self.top_k, dim=-1)
        mass = selected.sum(-1, keepdim=True)
        if self.renormalize:
            mass = torch.ones_like(mass)
        masked = torch.full_like(logits, -10000).scatter(1, indices, selected.log())
        return (hidden, masked, mass)


class CPURoutedFFN(torch.nn.Module):
    def __init__(self, ffn):
        super().__init__()
        self.ffn = ffn

    def forward(self, hidden, router_logits, selected_mass, tag):
        _ = tag.shape[0]
        experts = self.ffn.experts
        intermediate = experts.w2_weight.shape[-1]
        routed = torch.ops.rbln_custom_ops.custom_moe_glu(
            hidden,
            experts.w13_weight[:, :intermediate, :],
            experts.w13_weight[:, intermediate:, :],
            experts.w2_weight,
            router_logits,
            experts.top_k,
            True,
            None,
        )
        routed = (routed.float() * selected_mass).to(hidden.dtype)
        if self.ffn.shared_expert is not None:
            routed = routed + self.ffn.shared_expert(hidden)
        return routed


class RoutedBinding:
    def __init__(self, runtime, router, input_order):
        (self.runtime, self.router, self.input_order) = (runtime, router, input_order)

    def inputs(self, hidden):
        values = self.router.inputs(hidden)
        return tuple(values[index] for index in self.input_order)


def capture_cpu_routed_ffn(compiled, hidden, tag, router, *, runtime_class=None):
    if runtime_class is None:
        from rebel.sync_runtime import DynamoRuntime

        runtime_class = DynamoRuntime
    original = runtime_class.run
    records = []
    values = router.inputs(hidden)

    def capture(runtime, *args, **kwargs):
        result = original(runtime, *args, **kwargs)
        records.append((runtime, args, kwargs, result))
        return result

    with patch.object(runtime_class, "run", capture):
        output = compiled(*values, tag)
    if len(records) != 1:
        raise RuntimeError("CPU-routed FFN needs exactly one SDK graph call")
    (runtime, inputs, named, result) = records[0]
    if (
        len(inputs) != 3
        or {id(v) for v in inputs} != {id(v) for v in values}
        or set(named) != {"out"}
        or (named["out"] is not None)
        or (not isinstance(result, (tuple, list)))
        or (len(result) != 1)
        or (result[0] is not output)
        or (output.shape != hidden.shape)
        or (output.dtype != torch.bfloat16)
        or (hidden.dtype != torch.bfloat16)
        or (output.device.type != "cpu")
        or (len(runtime._input_profile) != 3)
        or (len(runtime._output_profile) != 1)
    ):
        raise RuntimeError("unsupported CPU-routed FFN runtime ABI")
    for profile, value in zip(
        (*runtime._input_profile, *runtime._output_profile), (*inputs, output)
    ):
        if (
            tuple(profile.shape) != tuple(value.shape)
            or profile.dtype != value.dtype
            or str(profile.device) != "cpu"
            or (value.device.type != "cpu")
            or (not value.is_contiguous())
        ):
            raise RuntimeError("CPU-routed FFN input/output profile mismatch")
    indices = {id(value): index for (index, value) in enumerate(values)}
    binding = RoutedBinding(runtime, router, tuple(indices[id(v)] for v in inputs))
    return (binding, output)
