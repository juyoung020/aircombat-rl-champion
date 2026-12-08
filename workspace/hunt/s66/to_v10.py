"""판 9 모델 (입력 108 = 94 + 특권 14) -> 판 10 (입력 390 = 94 x 4 + 특권 14).  지금 프레임 자리에 옛 가중치, 과거 세 프레임 자리 0
-- 변환 직후 행동 · 가치가 옛 모델과 같다 (같은지 끝에서 잰다).  정규화 통계는 프레임마다 같은 값으로 편다."""
import os, sys, io, zipfile
os.environ.setdefault("AIRCOMBAT_ACTION_GRID", "q27")
S = r"C:\aircombat-rl-private\student"; sys.path.insert(0, os.path.join(S, "gpu")); sys.path.insert(0, S)
import torch
import my_network as N
import train_gpu as TG
src, dst = sys.argv[1], sys.argv[2]
d = torch.load(io.BytesIO(zipfile.ZipFile(src).read("policy.pth")), map_location="cpu", weights_only=False)
D, P, K = 94, 14, 4
W = D * K + P
old = N.load(src, "cpu")
m = TG.build(W, int(old.action_space.n), "cpu", 0, 65536, 10 ** 12, None, version=10)
sd = m.policy.state_dict()
for k, v in d.items():
    if not hasattr(v, "shape") or k not in sd:
        continue
    t = sd[k]
    if tuple(v.shape) == tuple(t.shape):
        sd[k] = v.clone()
    elif v.dim() == 1 and v.shape[0] == D + P:
        sd[k] = torch.cat((v[:D].repeat(K), v[D:]))
    elif v.dim() == 2 and v.shape[1] == D + P:
        z = torch.zeros(v.shape[0], W, dtype=v.dtype)
        z[:, D * (K - 1):D * K] = v[:, :D]
        z[:, D * K:] = v[:, D:]
        sd[k] = z
    else:
        raise SystemExit(f"모양 못 맞춤 {k} {tuple(v.shape)} -> {tuple(t.shape)}")
miss = [k for k in sd if k not in d]
print("옛 파일에 없는 키", miss)
m.policy.load_state_dict(sd)
m.ent_coef = float(old.ent_coef)
m.obs_version = 10
m.save(dst)
# 같은가: 무작위 과거 + 같은 지금 프레임
g = torch.Generator().manual_seed(0)
x = torch.randn(4096, D + P, generator=g) * 2
h = torch.randn(4096, D * (K - 1), generator=g) * 2
x16 = torch.cat((h, x), 1).half().float(); x9 = x16[:, D * (K - 1):]
m2 = N.load(dst, "cpu")
with torch.no_grad():
    a9 = old.policy.get_distribution(x9).distribution.logits; a10 = m2.policy.get_distribution(x16).distribution.logits
    v9 = old.policy.predict_values(x9); v10 = m2.policy.predict_values(x16)
print("판", N.version_of(m2), "폭", m2.observation_space.shape, " logits 최대 차", float((a9 - a10).abs().max()),
      " argmax 일치", float((a9.argmax(-1) == a10.argmax(-1)).float().mean()), " 가치 최대 차", float((v9 - v10).abs().max()))
