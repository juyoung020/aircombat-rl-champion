"""고친 · 섞은 가중치 -> 정책 zip (12-01) -- mergekit-pytorch · 손 수정 결과를 학습 · 뷰어 · 검증이 그대로 읽는 SB3 zip 으로.

    python policy_pack.py <가중치 (.safetensors | .pth | .pt)> <바탕 zip> <나갈 zip>

바탕 zip 을 통째로 베끼고 그 안의 policy.pth 만 바꾼다.  키마다 바탕의 자료형 · 모양으로 되돌린다 (mergekit 은 전부 float 로 내보내
정수 · bool 버퍼 -- 행동표 `act_table` · `act_factor` · `keep` -- 가 실수가 된다).  가중치에 없는 키는 바탕 값 그대로.
학습 폴더 (`hunt/s68`) 의 파일에는 쓰지 않는다 -- 나갈 zip 이 `hunt/s68` 안이면 거부.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import torch


def load_weights(p: Path) -> dict:
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(p))
    return torch.load(str(p), map_location="cpu", weights_only=False)


def pack(wpath: str, base_zip: str, out_zip: str) -> dict:
    out = Path(out_zip)
    if "hunt/s68" in out.resolve().as_posix().replace("\\", "/"):
        raise SystemExit("학습 폴더 (hunt/s68) 에는 쓰지 않는다 -- 다른 곳으로")
    zb = zipfile.ZipFile(base_zip)
    base = torch.load(io.BytesIO(zb.read("policy.pth")), map_location="cpu", weights_only=False)
    w = load_weights(Path(wpath))
    new, changed, kept, extra = {}, 0, 0, sorted(set(w) - set(base))
    for k, v in base.items():
        if k in w:
            src = w[k].reshape(v.shape)
            if src.dtype == v.dtype:
                t = src.clone()
            elif v.dtype == torch.bool:
                t = src.float() > 0.5
            elif not v.dtype.is_floating_point:
                t = src.float().round().to(v.dtype)
            else:
                t = src.to(v.dtype)
            changed += int(not torch.equal(t, v))
            new[k] = t
        else:
            new[k] = v
            kept += 1
    buf = io.BytesIO()
    torch.save(new, buf)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zo:
        for it in zb.infolist():
            zo.writestr(it, buf.getvalue() if it.filename == "policy.pth" else zb.read(it.filename))
    return dict(out=str(out), changed_keys=changed, from_base=kept, ignored_extra=extra)


if __name__ == "__main__":
    print(pack(*sys.argv[1:4]))
