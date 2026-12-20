"""从本目录运行。用稀疏直接解复核存档根，并检查内壁最低温度、风险区和能量平衡。"""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.sparse.linalg import spsolve

base = Path(__file__).resolve().parent / "程序及数据文件"
sys.path.insert(0, str(base / "code"))
from solver import build_chimney_mesh, assemble_chimney

data = json.loads((base / "data/summary.json").read_text(encoding="utf-8"))
for row in data["exp2"]["critical_k1"]["grids"]:
    h = row["h"]
    mesh = build_chimney_mesh(h=h)
    idx = mesh["node_to_idx"]
    a, b = mesh["na"], mesh["nb"]
    assert mesh["N"] == row["N"] == (b+1)**2-a*a
    def solve(k):
        A, rhs = assemble_chimney(mesh, k1=k)
        assert (A - A.T).nnz == 0
        t = spsolve(A, rhs)
        inner = t[[idx[a,j] for j in range(a+1)]]
        other = t[[idx[j,a] for j in range(a+1)]]
        assert np.max(np.abs(inner-other)) < 1e-8
        assert np.argmin(inner) == a
        assert np.all(np.diff(inner) <= 1e-9)
        qin = 8*30*np.trapz(180-inner, dx=h)
        qout = 8*25*np.trapz(t[[idx[b,j] for j in range(b+1)]]+10, dx=h)
        assert abs(qin-qout)/qin < 1e-9
        return inner, qin
    root = row["k_crit"]
    g = solve(root)[0][-1]-135
    assert abs(g) < 1e-7
    tcheck = solve(0.9092)[0][-1]
    assert abs(tcheck-row["T_at_work_k"]) < 1e-7
    profile, q = solve(1.4)
    y = np.interp(135., profile[::-1], np.arange(a+1)[::-1]*h)
    print(f"h={h:g} N={mesh['N']} k={root:.11f} g_ref={g:.4e} T(0.9092)={tcheck:.8f} T_base={profile[-1]:.9f} Q={q:.7f} y={y:.9f} risk={100*(1-y/.4):.6f}%")
    if h == .01:
        assert abs(q-data["exp2"]["metrics_base"]["Q_in_trap"]) < 1e-7
        assert abs(y-data["exp2"]["y_dew"]) < 1e-9
        for item in data["exp2"]["k1_sweep"]:
            p, _ = solve(item["k1"])
            assert abs(p[-1]-item["T_in_min"]) < 1e-7
        print("15 samples checked. Near dew point:",profile[-4:-2])
