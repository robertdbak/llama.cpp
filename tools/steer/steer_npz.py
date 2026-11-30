#!/usr/bin/env python3
"""Standalone ctypes wrapper & CLI for `libsteer.so` + pickle-free `.npz` / `.carto.npz` sidecars."""

from __future__ import annotations

import argparse
import ctypes as C
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np


def _default_lib_path() -> Path:
    here = Path(__file__).resolve().parent
    cand = here.parents[1] / "build" / "bin" / "libsteer.so"
    return cand


def bind_libsteer(lib_path: Optional[Path] = None) -> C.CDLL:
    lp = Path(lib_path) if lib_path is not None else _default_lib_path()
    lib = C.CDLL(str(lp))
    P, I, F, S = C.c_void_p, C.c_int, C.c_float, C.c_char_p
    PF, PI = C.POINTER(F), C.POINTER(I)
    for name, (res, args) in {
        "steer_open": (P, [S, I, I]),
        "steer_close": (None, [P]),
        "steer_n_embd": (I, [P]),
        "steer_n_layer": (I, [P]),
        "steer_n_vocab": (I, [P]),
        "steer_n_ctx": (I, [P]),
        "steer_n_ff": (I, [P, I]),
        "steer_layer_type": (S, [P, I]),
        "steer_tokenize": (I, [P, S, PI, I, I, I]),
        "steer_tokenize_with_offsets": (I, [P, S, PI, PI, PI, I, I, I]),
        "steer_piece": (I, [P, I, S, I, I]),
        "steer_is_eog": (I, [P, I]),
        "steer_chat": (I, [P, S, S, I]),
        "steer_decode": (I, [P, PI, I, I]),
        "steer_decode_embd": (I, [P, PF, I, I, I]),
        "steer_logits": (PF, [P, PI]),
        "steer_mark": (I, [P]),
        "steer_rewind": (I, [P, I]),
        "steer_cayley": (I, [P, I, I, PF, PF, I]),
        "steer_cayley_clear": (None, [P]),
        "steer_transplant": (I, [P, I, PF, PF, F, I]),
        "steer_transplant_clear": (None, [P]),
        "steer_capture": (None, [P, I]),
        "steer_capture_carto": (None, [P, PI, I]),
        "steer_carto_state": (PF, [P, I, PI]),
        "steer_npz_last_error": (S, []),
        "steer_npz_load": (P, [S]),
        "steer_npz_free": (None, [P]),
        "steer_npz_summary": (S, [P]),
        "steer_npz_apply": (I, [P, P, S, S, I, F, F, I, I, S, S]),
        "steer_npz_clear": (None, [P]),
        "steer_npz_capture_enable": (I, [P, P, I]),
        "steer_npz_read_json": (S, [P, P, S, I, I]),
    }.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect or run a pickle-free .npz / .carto.npz sidecar with steer-geom libsteer.so")
    ap.add_argument("--npz", required=True, help="Path to .npz or .carto.npz sidecar")
    ap.add_argument("--model", default="", help="Optional GGUF model path")
    ap.add_argument("--npz-model", default="", help="Model alias / observer / port name inside multi-model .npz")
    ap.add_argument("--mode", default="auto", help="auto | cayley | transplant | scrub | denoise | ot | tunnel | cvec")
    ap.add_argument("--layer", type=int, default=-1, help="0-based layer index (-1 = auto)")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--steer", default="", help="Comma-separated NAME:VAL shifts")
    ap.add_argument("--pins", default="", help="Comma-separated invariant names")
    ap.add_argument("--prompt", default="Explain why mutual calibration of 3+ observers removes private noise.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--ngl", type=int, default=99, help="GPU layers to offload (falls back to 12/0 if VRAM busy)")
    ap.add_argument("--lib", default="", help="Optional path to libsteer.so")
    args = ap.parse_args()

    lib = bind_libsteer(Path(args.lib) if args.lib else None)
    b = lib.steer_npz_load(args.npz.encode("utf-8"))
    if not b:
        err = (lib.steer_npz_last_error() or b"failed").decode("utf-8", errors="replace")
        print(f"error: {err}", file=sys.stderr)
        return 1
    try:
        print("NPZ Summary:", lib.steer_npz_summary(b).decode("utf-8"))
        if not args.model:
            return 0
        h = None
        for ngl in ([args.ngl, 12, 0] if args.ngl > 12 else [args.ngl, 0]):
            h = lib.steer_open(args.model.encode("utf-8"), 2048, int(ngl))
            if h:
                break
        if not h:
            print(f"error: failed to load GGUF model {args.model}", file=sys.stderr)
            return 1
        try:
            u = args.prompt.encode("utf-8")
            cbuf = C.create_string_buffer(max(4096, len(u) * 2))
            nc = lib.steer_chat(h, u, cbuf, len(cbuf))
            txt = cbuf.raw[:nc].decode("utf-8", errors="replace") if nc > 0 else args.prompt
            if txt.endswith("<|im_start|>assistant\n"):
                txt += "<think></think>"
            tb = txt.encode("utf-8")
            tarr = (C.c_int * (len(tb) + 32))()
            nt = lib.steer_tokenize(h, tb, tarr, len(tb) + 32, 0, 1)
            seq = [int(tarr[i]) for i in range(nt)]

            lib.steer_npz_capture_enable(h, b, args.layer)
            c_seq = (C.c_int * len(seq))(*seq)
            lib.steer_decode(h, c_seq, len(seq), 2)
            lib.steer_capture(h, 0)
            snap = json.loads(lib.steer_npz_read_json(h, b, args.npz_model.encode(), args.layer, -1).decode("utf-8"))
            print("Prompt Telemetry:", json.dumps(snap, indent=2))

            rc = lib.steer_npz_apply(
                h, b, args.npz_model.encode(), args.mode.encode(), args.layer,
                float(args.strength), 0.0, 0, 1, args.steer.encode(), args.pins.encode()
            )
            if rc != 0:
                print("apply error:", lib.steer_npz_last_error().decode("utf-8"), file=sys.stderr)
                return 1

            n_vocab = lib.steer_n_vocab(h)
            n_out = C.c_int()
            p_log = lib.steer_logits(h, C.byref(n_out))
            logits = np.ctypeslib.as_array(p_log, shape=(n_out.value, n_vocab))[-1].copy()
            gen = []
            for _ in range(args.max_tokens):
                tok = int(np.argmax(logits))
                if lib.steer_is_eog(h, tok):
                    break
                gen.append(tok)
                seq.append(tok)
                c_seq = (C.c_int * len(seq))(*seq)
                lib.steer_decode(h, c_seq, len(seq), 0)
                p_log = lib.steer_logits(h, C.byref(n_out))
                logits = np.ctypeslib.as_array(p_log, shape=(n_out.value, n_vocab))[-1].copy()

            pbuf = C.create_string_buffer(256)
            pieces = []
            for tok in gen:
                np_b = lib.steer_piece(h, tok, pbuf, len(pbuf), 0)
                if np_b > 0:
                    pieces.append(pbuf.raw[:np_b])
            print("Reply:", b"".join(pieces).decode("utf-8", errors="replace"))
        finally:
            lib.steer_close(h)
    finally:
        lib.steer_npz_free(b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
