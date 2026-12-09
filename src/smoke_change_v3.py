"""Smoke test: stage-1 ckpt + unfrozen MLPs + ST encoder, one fwd/bwd on a small batch."""
import math
import torch

import main_change as mc
from data_change import ChangePairDataset, change_collate

torch.manual_seed(0)

args = type("A", (), {})()
args.init_ckpt = "/home/susanket/esri-vlm/esri-vlm/final-stage1/checkpoints/epoch=345-step=2043822.ckpt"
args.st_num_layers, args.st_num_heads, args.st_ff_dim, args.st_dropout = 4, 8, 1024, 0.0
args.freeze_base = False
args.base_proj_type, args.base_proj_layers, args.base_proj_heads, args.base_proj_ff = "mlp", 2, 8, 1024
args.learning_rate, args.base_learning_rate, args.warmup_steps = 3e-4, 5e-5, 300
args.emb_dir = "/data/susanket/vlm/data-change-v2/emb"

print("[smoke] building module (unfrozen base + ST encoder) ...")
model = mc._make_module(args)

dev = torch.device("cuda:0")
model.to(dev)
model.trainer = None  # _step logs via self.log; use a manual step instead
model.train()

ds = ChangePairDataset(args.emb_dir, "train")
B = 64
batch = change_collate([ds[i] for i in range(B)])
batch = {k: v.to(dev) for k, v in batch.items()}
print(f"[smoke] batch: before {tuple(batch['before'].shape)} {batch['before'].dtype} | "
      f"caption {tuple(batch['caption'].shape)}")

# manual step (self.log needs a trainer, so replicate _step's core)
logits, img, txt = model.model(batch["before"], batch["after"], batch["caption"])
eye = torch.eye(B, dtype=torch.bool, device=logits.device)
loss = model.pair_loss(logits, eye)
print(f"[smoke] loss = {float(loss):.6f}  (finite={math.isfinite(float(loss))})")
print(f"[smoke] img {tuple(img.shape)} norm={float(img.norm(dim=-1).mean()):.4f} | "
      f"txt {tuple(txt.shape)} norm={float(txt.norm(dim=-1).mean()):.4f}")
print(f"[smoke] logit_scale={float(model.model.base.logit_scale):.4f} "
      f"logit_bias={float(model.model.base.logit_bias):.4f}")
loss.backward()

def grad_stats(prefix):
    withg = nog = 0
    missing = []
    for n, p in model.model.named_parameters():
        if not n.startswith(prefix):
            continue
        if p.requires_grad:
            if p.grad is not None and float(p.grad.abs().sum()) > 0:
                withg += 1
            else:
                nog += 1
                missing.append(n)
    return withg, nog, missing

b_w, b_n, b_miss = grad_stats("base.")
s_w, s_n, s_miss = grad_stats("st.")
print(f"[smoke] base params with grad: {b_w} / missing: {b_n}" + (f" {b_miss}" if b_miss else ""))
print(f"[smoke] st   params with grad: {s_w} / missing: {s_n}" + (f" {s_miss}" if s_miss else ""))

# check the two LR groups
base_lr = sum(p.numel() for p in model.model.base.parameters() if p.requires_grad)
st_lr = sum(p.numel() for p in model.model.st.parameters() if p.requires_grad)
print(f"[smoke] trainable: base={base_lr:,}  st={st_lr:,}  total={base_lr + st_lr:,}")

# sanity: pair of identical frames should score >= a different pair
same = model.model.encode_pair(batch["before"], batch["before"])
diff = model.model.encode_pair(batch["before"], batch["after"])
cap = model.model.encode_caption(batch["caption"])
s_same = (torch.nn.functional.normalize(same, dim=-1) * torch.nn.functional.normalize(cap, dim=-1)).mean()
s_diff = (torch.nn.functional.normalize(diff, dim=-1) * torch.nn.functional.normalize(cap, dim=-1)).mean()
print(f"[smoke] cos(pair_samesame, cap)={float(s_same):.4f}  cos(pair_beforeafter, cap)={float(s_diff):.4f}")

assert math.isfinite(float(loss)), "loss not finite"
assert b_w > 0 and s_w > 0, "some trainable params got no gradient"
assert b_n == 0 and s_n == 0, f"params without grad: base={b_n} st={s_n}"
print("[smoke] OK - forward/backward/loss path is sound, all params trained")
