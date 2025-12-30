#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
st_qk.py — Robust Tensor Loader & Inspector + CSV Dump

用法示例：
  # 只打印基本信息
  python utils/st_qk.py --pt /home/tmp/newv/vafter_first.pt

  # 从第 1001 个元素开始导出 2048 个到 csv（0 基索引 -> 1000）
  python utils/st_qk.py --pt /home/tmp/newv/vafter_first.pt \
      --dump-csv /home/tmp/newv/out.csv --start-index 1000 --count 2048

  # 从倒数第 500 个开始导出（若未指定 count 则导出到结尾）
  python utils/st_qk.py --pt /home/tmp/newv/vafter_first.pt \
      --dump-csv /home/tmp/newv/out.csv --start-index -500
"""

import argparse
import os
import time
import zipfile
from typing import Any, Dict, Tuple, Optional

import torch
import numpy as np
import pandas as pd


# -------------------- helpers: flatten & pick --------------------

def _flatten_tensors(obj: Any, pool: Dict[str, torch.Tensor], prefix: str = ""):
    if isinstance(obj, torch.Tensor):
        pool[prefix or "tensor"] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            name = f"{prefix}.{k}" if prefix else str(k)
            _flatten_tensors(v, pool, name)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            name = f"{prefix}[{i}]" if prefix else f"[{i}]"
            _flatten_tensors(v, pool, name)


def _pick_best_tensor(pool: Dict[str, torch.Tensor],
                      prefer_dtype: Optional[torch.dtype] = None,
                      prefer_ndim: Optional[int] = None) -> Tuple[str, torch.Tensor]:
    if not pool:
        raise RuntimeError("候选张量池为空")

    def score(name: str, t: torch.Tensor):
        s = 0
        if prefer_ndim is not None:
            s -= abs((t.ndim or 0) - prefer_ndim) * 10
            if t.ndim == prefer_ndim:
                s += 15
        if any(k in (name or "").lower() for k in ("v", "o", "out", "output", "logits", "scores", "probs")):
            s += 5
        if t.ndim in (4, 2):
            s += 2
        if t.numel() > 0:
            s += 1
        if prefer_dtype is not None and t.dtype == prefer_dtype:
            s += 1
        return (s, t.numel())

    return max(pool.items(), key=lambda kv: score(kv[0], kv[1]))


# -------------------- robust loader --------------------

def load_tensor_any(path: str,
                    map_location: str = "cpu",
                    prefer_dtype: Optional[torch.dtype] = None,
                    prefer_ndim: Optional[int] = 4) -> Tuple[torch.Tensor, str]:
    obj = torch.load(path, map_location=map_location, weights_only=False)

    if isinstance(obj, torch.Tensor):
        return obj, "pt:tensor"

    if isinstance(obj, dict):
        if "tensor" in obj and isinstance(obj["tensor"], torch.Tensor):
            return obj["tensor"], "dict:tensor"
        if obj.get("kind") == "tensor_dump" and "tensor" in obj and isinstance(obj["tensor"], torch.Tensor):
            return obj["tensor"], "dict:tensor_dump"

    if isinstance(obj, (list, tuple, dict)):
        pool: Dict[str, torch.Tensor] = {}
        _flatten_tensors(obj, pool)
        if pool:
            k, t = _pick_best_tensor(pool, prefer_dtype, prefer_ndim)
            return t, f"container:{k}"

    try:
        if zipfile.is_zipfile(path):
            try:
                m = torch.jit.load(path, map_location=map_location)
                pool: Dict[str, torch.Tensor] = {}
                try:
                    for k, v in dict(m.state_dict()).items():
                        if isinstance(v, torch.Tensor):
                            pool[f"sd:{k}"] = v
                except Exception:
                    pass
                try:
                    for k, v in m.named_buffers():
                        if isinstance(v, torch.Tensor):
                            pool[f"buf:{k}"] = v
                except Exception:
                    pass
                try:
                    for k, p in m.named_parameters():
                        if isinstance(p, torch.nn.Parameter):
                            pool[f"par:{k}"] = p.data
                except Exception:
                    pass
                pool4 = {k: v for k, v in pool.items() if v.ndim == prefer_ndim}
                if pool4:
                    k, t = _pick_best_tensor(pool4, prefer_dtype, prefer_ndim)
                    return t, f"torchscript:{k}"
                if pool:
                    k, t = _pick_best_tensor(pool, prefer_dtype, prefer_ndim)
                    return t, f"torchscript:{k}"
                try:
                    out = m()
                    if isinstance(out, torch.Tensor):
                        return out, "torchscript:forward()"
                    pool2: Dict[str, torch.Tensor] = {}
                    _flatten_tensors(out, pool2)
                    if pool2:
                        k, t = _pick_best_tensor(pool2, prefer_dtype, prefer_ndim)
                        return t, f"torchscript:forward:{k}"
                except Exception:
                    pass
            except Exception:
                pass
    except Exception:
        pass

    raise RuntimeError(f"无法从 {path} 提取 Tensor（读取到类型: {type(obj)}）")


# -------------------- pretty print --------------------

def _dtype_name(dt: torch.dtype) -> str:
    try:
        return str(dt)
    except Exception:
        return repr(dt)


def print_tensor_info(t: torch.Tensor, src: str, path: str):
    shape = tuple(t.shape)
    stride = tuple(t.stride())
    print(f"[raw] src={src}")
    print(f"      path={path}")
    print(f"      dtype={_dtype_name(t.dtype)}, shape={shape}, stride={stride}, contig={t.is_contiguous()}")


# -------------------- main --------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="/home/fstmp/spkernels/qks/qk_int32_first.pt")
    ap.add_argument("--map-location", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--prefer-ndim", type=int, default=4)
    ap.add_argument("--prefer-dtype", type=str, default="float16")
    ap.add_argument("--dump-pt", type=str, default=None)
    ap.add_argument("--dump-npy", type=str, default=None)
    ap.add_argument("--dump-csv", type=str, default="/home/fstmp/spkernels/qks/qk.csv", help="把选定范围的元素保存到 csv")
    ap.add_argument("--num-values", type=int, default=10000, help="csv 默认导出的元素个数（当未指定 --count 时）")

    # 新增范围控制参数
    ap.add_argument("--start-index", type=int, default=567422,
                    help="从第几个元素开始（0 基；可为负，-1 表示最后一个）")
    ap.add_argument("--count", type=int, default=9000,
                    help="读取多少个元素；未指定则回退到 --num-values")

    args = ap.parse_args()

    prefer_dtype_map = {
        "float16": torch.float16, "half": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float32": torch.float32, "float": torch.float32,
        "uint8": torch.uint8, "int8": torch.int8
    }
    prefer_dtype = prefer_dtype_map.get(args.prefer_dtype.lower(), None)

    st = os.stat(args.pt)
    print(f"[file] {args.pt}  mtime={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.st_mtime))}  size={st.st_size}")

    t, how = load_tensor_any(args.pt,
                             map_location=args.map_location,
                             prefer_dtype=prefer_dtype,
                             prefer_ndim=args.prefer_ndim)

    print_tensor_info(t, how, args.pt)

    if args.dump_pt:
        torch.save(t, args.dump_pt)
        print(f"[dump] wrote pure tensor to {args.dump_pt}")

    if args.dump_npy:
        np.save(args.dump_npy, t.detach().to(torch.float32).cpu().numpy())
        print(f"[dump] wrote float32 .npy to {args.dump_npy}")

    if args.dump_csv:
        # 先拿到扁平化的原 dtype 张量（不立刻转 float）
        flat_t = t.flatten().detach().cpu()
        total = flat_t.numel()

        # 规范化起点（支持负索引）
        start = args.start_index
        if start < 0:
            start = total + start
        start = max(0, min(start, total))

        # 规范化数量
        count = args.count if args.count is not None else args.num_values
        count = 0 if count is None else max(0, count)
        end = min(start + count, total)

        # 切片
        sel_len = max(0, end - start)
        sel_t = flat_t.narrow(0, start, sel_len)

        # 导出逻辑：浮点 / 复数 / 整数分别处理
        if sel_t.is_complex():
            sel_np = sel_t.to(torch.complex64).numpy()
            finite = int(np.isfinite(sel_np).sum())
            num_nan = int(np.isnan(sel_np).sum())
            num_inf = int(np.isinf(sel_np).sum())
            print(f"[diag] exporting complex: count={sel_np.size}, finite={finite}, NaN={num_nan}, Inf={num_inf}")
            df = pd.DataFrame({"real": sel_np.real, "imag": sel_np.imag})
            df.to_csv(args.dump_csv, index=False, na_rep="NaN")
        elif sel_t.is_floating_point():
            sel_np = sel_t.to(torch.float32).numpy()
            finite = int(np.isfinite(sel_np).sum())
            num_nan = int(np.isnan(sel_np).sum())
            num_inf = int(np.isinf(sel_np).sum())
            print(f"[diag] exporting floats: count={sel_np.size}, finite={finite}, NaN={num_nan}, Inf={num_inf}")
            df = pd.DataFrame(sel_np, columns=["value"])
            df.to_csv(args.dump_csv, index=False, na_rep="NaN")
        else:
            sel_np = sel_t.to(torch.int64).numpy()
            rows = list(zip(range(start, start + sel_np.size), sel_np.tolist()))
            df = pd.DataFrame(rows, columns=["index", "value"])
            df.to_csv(args.dump_csv, index=False)

        print(f"[dump] wrote range [{start}, {end}) ({end - start} values) to {args.dump_csv} / total={total}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
