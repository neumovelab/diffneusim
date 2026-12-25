# Portions of this file (tri_unpack, and decode's header, bit-mask and contact-table unpacking) are translated from NablaEngine
# (https://github.com/sailab-ai/NablaEngine at 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820, src/nablaengine/g1_engine/tape.py:
# tri_unpack, decode), Copyright 2026 The NablaEngine Authors, licensed under the Apache License, Version 2.0. Changed by this
# project: the layout read from core/soft/tape.h through the C ABI; float64 records besides float32, with a check that every
# integer word has a zero high half; this project's flag bits, from one table; the contact table taken as the low and high
# halves of its words; the header's contact and row counts widened past 8 bits by the reserved word in a larger X14_CAPACITY
# build's record; L_H and L_Q returned unpacked; the POSE and MUS blocks; the padding words returned. See NOTICE.
"""D16 L4: the tape record (core/soft/tape.h) from Python. The layout comes from the C header through the C ABI
(soft_tape_layout), so there is one source of truth; decode() splits records into fields the way B's reader does.
Records are float32 words (production) or float64 words (the f64 build): integer fields are stored bitwise, a u32 in a
float word and the same u32 zero-extended in a double word, so they are read by reinterpreting the words, never by value.
"""
import ctypes

import numpy as np

KEYS = ("nq", "nv", "ntri", "maxcon", "maxrows", "hdr", "flags", "min_nu", "reserved", "clamp", "zone", "con", "qpos", "qvel",
        "qacc", "qadv", "LH", "LQ", "words", "n_clamp", "n_zone", "n_con", "npose", "pose", "nmus", "mus")
FLAGS = dict(overflow=1 << 0, nonconv=1 << 9, singular=1 << 10, warm=1 << 12, stalled=1 << 13, pose=1 << 14, mus=1 << 15)
CON_NONE = 0xFFFF
MAXCON, MAXROWS = 64, 192   # the GPU capacities (core/soft/gpu/l2.cuh kMaxCon, kMaxRows)


def layout(lib, nq, nv, maxcon=MAXCON, maxrows=MAXROWS, npose=0, nmus=0):
    """npose > 0: the optional POSE block (the bodies' frames at the substep's input q) after L_Q; nmus > 0: the optional MUS
    block (lce_prev [nmus]) after it. Through soft_tape_layout2 (26 entries: the 24 of soft_tape_layout, then nmus, mus)."""
    # the library's own count and names must equal KEYS (an entry inserted in the C array would otherwise shift every later
    # index silently)
    getattr(lib, "soft_tape_layout2_keys").restype = ctypes.c_char_p
    n_lib, k_lib = int(getattr(lib, "soft_tape_layout2_count")()), getattr(lib, "soft_tape_layout2_keys")().decode()
    assert n_lib == len(KEYS) and k_lib == ",".join(KEYS), (n_lib, len(KEYS), k_lib, ",".join(KEYS))
    out = np.zeros(len(KEYS), np.int32)
    lib.soft_tape_layout2(nq, nv, maxcon, maxrows, npose, nmus, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    return dict(zip(KEYS, (int(x) for x in out)))


def words_u32(rec):
    """the records' words as u32 (the low half of a double word)"""
    r = np.ascontiguousarray(rec)
    if r.dtype == np.float32:
        return r.view(np.uint32)
    assert r.dtype == np.float64
    return (r.view(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def tri_unpack(packed, n):
    i, j = np.tril_indices(n)
    out = np.zeros(packed.shape[:-1] + (n, n), packed.dtype)
    out[..., i, j] = packed[..., i * (i + 1) // 2 + j]
    return out


def decode(rec, lay):
    """records (..., words) -> dict: ncon, nefc, nlim, niter, flags (+ one bool per FLAGS key), min_nu, clamp (bool, nv),
    zone (bool, maxrows), pair / slot (int, maxcon; -1 past ncon), qpos, qvel, qacc, qacc_adv, L_H, L_Q (lower, nv x nv), lce_prev as
    stored (an X14_LANE_WORLD build stores its MUS blocks by chunks of 32 worlds: lane_world.mus_block turns a substep's blocks)"""
    a = np.ascontiguousarray(rec)
    assert a.shape[-1] == lay["words"], (a.shape, lay["words"])
    u = words_u32(a).astype(np.int64)
    if a.dtype == np.float64:   # an int word of the f64 record has its high half zero
        hi = a.view(np.uint64) >> np.uint64(32)
        ints = [lay["hdr"], lay["flags"], lay["reserved"]] + list(range(lay["clamp"], lay["qpos"]))
        assert not hi[..., ints].any(), "an integer word of the f64 record has a nonzero high half"
    hdr, flags = u[..., lay["hdr"]], u[..., lay["flags"]]
    res = u[..., lay["reserved"]]   # a wide layout's high count bits (tape.h tape_wide); 0 in the default record
    out = dict(ncon=(hdr & 255) | (res & 255) << 8, nefc=((hdr >> 8) & 255) | ((res >> 8) & 255) << 8, nlim=(hdr >> 16) & 255, niter=hdr >> 24, flags=flags,
               reserved=u[..., lay["reserved"]], min_nu=a[..., lay["min_nu"]])
    for k, b in FLAGS.items():
        out[k] = (flags & b) != 0
    nv, nr, nc = lay["nv"], lay["maxrows"], lay["maxcon"]
    bits = lambda w: ((w[..., :, None] >> np.arange(32)) & 1).astype(bool).reshape(w.shape[:-1] + (-1,))  # noqa: E731
    out["clamp"] = bits(u[..., lay["clamp"]:lay["clamp"] + lay["n_clamp"]])[..., :nv]
    out["zone"] = bits(u[..., lay["zone"]:lay["zone"] + lay["n_zone"]])[..., :nr]
    cw = u[..., lay["con"]:lay["con"] + lay["n_con"]]
    e = np.stack([cw & 0xFFFF, cw >> 16], -1).reshape(cw.shape[:-1] + (-1,))[..., :nc]
    past = np.arange(nc) >= out["ncon"][..., None]
    out["con_raw"] = e
    out["pair"], out["slot"] = np.where(past, -1, e & 511), np.where(past, -1, e >> 9)
    for name, key, n in (("qpos", "qpos", lay["nq"]), ("qvel", "qvel", nv), ("qacc", "qacc", nv), ("qacc_adv", "qadv", nv)):
        out[name] = a[..., lay[key]:lay[key] + n]
    out["L_H"] = tri_unpack(a[..., lay["LH"]:lay["LH"] + lay["ntri"]], nv)
    out["L_Q"] = tri_unpack(a[..., lay["LQ"]:lay["LQ"] + lay["ntri"]], nv)
    np_, nm_ = lay["npose"], lay.get("nmus", 0)   # (a layout read from an older file has no nmus: 0)
    end_q = lay["pose"] if np_ > 0 else (lay["mus"] if nm_ > 0 else lay["words"])
    pads = [range(lay["qadv"] + nv, lay["LH"]), range(lay["LH"] + lay["ntri"], lay["LQ"]),
            range(lay["LQ"] + lay["ntri"], end_q)]
    if np_ > 0:
        o = lay["pose"]
        out["xpos"] = a[..., o:o + 3 * np_].reshape(a.shape[:-1] + (np_, 3))
        out["xquat"] = a[..., o + 3 * np_:o + 7 * np_].reshape(a.shape[:-1] + (np_, 4))
        pads.append(range(o + 7 * np_, lay["mus"] if nm_ > 0 else lay["words"]))
    if nm_ > 0:
        out["lce_prev"] = a[..., lay["mus"]:lay["mus"] + nm_]
        pads.append(range(lay["mus"] + nm_, lay["words"]))
    assert (out["pose"] == (np_ > 0)).all(), "the flags' POSE bit disagrees with the layout"
    assert (out["mus"] == (nm_ > 0)).all(), "the flags' MUS bit disagrees with the layout"
    out["pad"] = np.concatenate([u[..., list(r)] for r in pads], -1)
    return out
