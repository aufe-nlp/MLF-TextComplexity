"""MLF: multi-layer fusion sentiment classifier (Section 4 of the paper).

Qwen3-4B-Base with LoRA (rank 16, alpha 32, dropout 0.05) on the query, key,
value and output projections and on the three feed-forward projections.
  Eq. (6)  the outputs of layers -1, -12 and -24 are layer-normalised (no
           learnable parameters) and mixed with softmax weights and a scale
  Eq. (7)  attention pooling over the comment's own tokens (template tokens
           are excluded), scorer = Linear(hidden, 256) - tanh - Linear(256, 1)
  Eq. (8)  [pooled, last-token state] -> Linear(2 * hidden, 512) - GELU ->
           Linear(512, C); the 512-dimensional hidden vector z is also the
           comment vector of the knowledge base (Section 5.4)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LAYERS = (-1, -12, -24)
LORA_R = 16
HEAD_HIDDEN = 512
DROPOUT = 0.1


class ScalarMix(nn.Module):
    """Eq. (6). The intermediate residual states of a pre-norm decoder are not
    normalised and differ in scale across layers, so each is normalised first."""

    def __init__(self, count, hidden):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(count))
        self.gamma = nn.Parameter(torch.ones(1))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden, elementwise_affine=False) for _ in range(count))

    def forward(self, states):
        w = torch.softmax(self.weights, dim=0)
        return self.gamma * sum(wi * norm(s) for wi, norm, s in zip(w, self.norms, states))


class MLF(nn.Module):
    def __init__(self, backbone, hidden, classes, layers=LAYERS, head_hidden=HEAD_HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.backbone = backbone
        self.layers = tuple(layers)
        self.mix = ScalarMix(len(self.layers), hidden)
        self.scorer = nn.Sequential(nn.Linear(hidden, 256), nn.Tanh(), nn.Linear(256, 1))
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, head_hidden), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Linear(head_hidden, classes)

    def head_parameters(self):
        return [p for m in (self.mix, self.scorer, self.proj, self.out) for p in m.parameters()]

    def forward(self, input_ids, attention_mask, pool_mask):
        """pool_mask marks the comment's own tokens: attention pooling skips the
        template, whose first token is the attention-sink position."""
        states = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True).hidden_states
        x = self.mix([states[i].float() for i in self.layers])
        last = attention_mask.sum(1) - 1
        anchor = x[torch.arange(x.size(0), device=x.device), last]
        scores = self.scorer(x).squeeze(-1).float().masked_fill(pool_mask == 0, -1e4)
        pooled = torch.einsum('bl,blh->bh', torch.softmax(scores, dim=-1), x.float())
        z = self.proj(torch.cat([pooled, anchor.float()], dim=-1))
        return self.out(z).float(), F.normalize(z.float(), dim=-1)


def load_backbone(path, device, grad_ckpt=True):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    backbone = AutoModel.from_pretrained(path, torch_dtype=dtype)
    backbone.config.use_cache = False
    if grad_ckpt:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    lora = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05,
                      target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
    return get_peft_model(backbone, lora).to(device)


def build(path, classes, device, grad_ckpt=True):
    backbone = load_backbone(path, device, grad_ckpt)
    return MLF(backbone, backbone.config.hidden_size, classes).to(device)
