"""D16 hand (core/soft/hand.h) from Python: the layout through the C ABI (soft_hand_layout), decode() into fields, and
expand() into the CPU law's dense rows, so a hand from k_pre (GPU) or from soft_hand (the CPU reference) can be compared with
rows.h. Integer words are stored bitwise (tape_format.words_u32)."""
import ctypes

import numpy as np

from diffneusim.engine.tape_format import tri_unpack, words_u32

KEYS = ("nv", "ntri", "nc", "nr", "kdof", "M", "qfrc", "qacc", "clamp", "counts", "min_nu", "conJ", "condof", "conmeta", "conmu",
        "aref", "efcD", "rowmeta", "words")
NC, NR, KDOF = 64, 192, 16   # the G1's hand capacities, NablaEngine's MAXCON / NEFC for the mjlab G1 (k_post's shared fast path
                             # is 32 / 128 inside them); the corpora's largest world has 33 contacts and 118 rows
ROW_LIMIT, ROW_FRICTIONLESS, ROW_PYRAMIDAL = 1, 2, 3


def layout(lib, nv, nc=NC, nr=NR, kdof=KDOF):
    # the library's own count and names must equal KEYS (an entry inserted in the C array would otherwise shift every later
    # index silently)
    getattr(lib, "soft_hand_layout_keys").restype = ctypes.c_char_p
    n_lib, k_lib = int(getattr(lib, "soft_hand_layout_count")()), getattr(lib, "soft_hand_layout_keys")().decode()
    assert n_lib == len(KEYS) and k_lib == ",".join(KEYS), (n_lib, len(KEYS), k_lib, ",".join(KEYS))
    out = np.zeros(len(KEYS), np.int32)
    lib.soft_hand_layout(nv, nc, nr, kdof, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    return dict(zip(KEYS, (int(x) for x in out)))


def decode(rec, h):
    """one record [words] -> dict of fields (the contact and row tables cut at ncon / nefc)"""
    a = np.ascontiguousarray(rec)
    assert a.shape == (h["words"],), (a.shape, h["words"])
    u = words_u32(a).astype(np.int64)
    nv, nc, nr, kd = h["nv"], h["nc"], h["nr"], h["kdof"]
    ncon, nefc, nlim, ovf = (int(u[h["counts"] + k]) for k in range(4))
    out = dict(M=tri_unpack(a[h["M"]:h["M"] + h["ntri"]], nv), qfrc_smooth=a[h["qfrc"]:h["qfrc"] + nv],
               qacc_smooth=a[h["qacc"]:h["qacc"] + nv], ncon=ncon, nefc=nefc, nlim=nlim, overflow=ovf,
               min_nu=a[h["min_nu"]])
    cl = u[h["clamp"]] | (u[h["clamp"] + 1] << 32)
    out["clamp"] = ((cl >> np.arange(nv)) & 1).astype(bool)
    out["conJ"] = a[h["conJ"]:h["conJ"] + nc * 3 * kd].reshape(nc, 3, kd)[:ncon]
    dw = u[h["condof"]:h["condof"] + (nc * kd + 3) // 4]
    out["condof"] = ((dw[:, None] >> (8 * np.arange(4))) & 255).reshape(-1)[:nc * kd].reshape(nc, kd)[:ncon]
    m = u[h["conmeta"]:h["conmeta"] + nc][:ncon]   # row0: bits 16-23, and the larger capacity's high bits 29-30 (hand.h; 0 otherwise)
    out.update(con_pair=m & 511, con_slot=(m >> 9) & 7, con_condim=(m >> 12) & 3, con_row0=((m >> 16) & 255) | ((m >> 29) & 3) << 8,
               con_nd=(m >> 24) & 31, con_mu=a[h["conmu"]:h["conmu"] + ncon])
    rm = u[h["rowmeta"]:h["rowmeta"] + nr][:nefc]
    out.update(aref=a[h["aref"]:h["aref"] + nefc], D=a[h["efcD"]:h["efcD"] + nefc], row_type=rm & 3,
               row_index=(rm >> 2) & 255, row_k=(rm >> 10) & 3, row_neg=((rm >> 12) & 1).astype(bool))
    return out


def expand(d, nv):
    """the dense J [nefc, nv] of a decoded hand (limits +-e_dof; contact rows Jn + s mu Jt(t), s = (+,-,+,-), t = (1,1,2,2))"""
    J = np.zeros((d["nefc"], nv), d["conJ"].dtype if d["ncon"] else np.float64)
    for r in range(d["nefc"]):
        t, i = int(d["row_type"][r]), int(d["row_index"][r])
        if t == ROW_LIMIT:
            J[r, i] = -1.0 if d["row_neg"][r] else 1.0
            continue
        nd = int(d["con_nd"][i])
        dofs = d["condof"][i, :nd]
        cj = d["conJ"][i]
        if t == ROW_FRICTIONLESS:
            J[r, dofs] = cj[0, :nd]
        else:
            k = int(d["row_k"][r])
            tt, s = (1 if k < 2 else 2), (1.0 if k % 2 == 0 else -1.0)
            J[r, dofs] = cj[0, :nd] + (s * d["con_mu"][i]) * cj[tt, :nd]
    return J
