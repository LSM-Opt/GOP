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
