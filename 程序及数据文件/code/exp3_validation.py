"""exp3_validation.py - 试验三：一维解析基准验证（对流边界与双层界面节点）与参数敏感性分析。"""

import json
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from solver import (assemble_chimney, build_chimney_mesh, postprocess, save_csv,
                    solve_cg, vec_to_grid)

H1, H2, T1, T2 = 30.0, 25.0, 180.0, -10.0


def analytic_slab(delta1, k1, delta2, k2):
    """双层平壁一维解析解：返回 (T_in, T_interface, T_out)。"""
    R = 1.0 / H1 + delta1 / k1 + (delta2 / k2 if delta2 > 0 else 0.0) + 1.0 / H2
    q = (T1 - T2) / R
    t_in = T1 - q / H1
    t_int = t_in - q * delta1 / k1
    t_out = t_int - (q * delta2 / k2 if delta2 > 0 else 0.0)
    return t_in, t_int, t_out


def run_slab_check(a=4.0, delta1=0.20, k1=1.40, k2=0.25):
    """取很大的内半宽 a，使 y=0 对称轴附近近似一维平壁，与解析解逐点对比。"""
    rows = []
    for delta2 in (0.0, 0.04):
        ana = analytic_slab(delta1, k1, delta2, k2)
        for h in (0.02, 0.01):
            mesh = build_chimney_mesh(a=a, delta1=delta1, delta2=delta2, h=h)
            A, b = assemble_chimney(mesh, k1=k1, k2=k2, h1=H1, T_inf1=T1, h2=H2, T_inf2=T2)
            T_vec, it, _, res, _ = solve_cg(A, b, tol=1e-12, max_iter=50000)
            g = vec_to_grid(mesh, T_vec)
            na, nb, nc = mesh["na"], mesh["nb"], mesh["nc"]
            num = (g[0, na], g[0, nb], g[0, nc])
            for name, tn, ta in zip(("内壁", "界面/砖外壁", "外壁"), num, ana):
                rows.append({
                    "delta2_mm": round(delta2 * 1000), "h": h, "N": mesh["N"], "cg_iters": it,
                    "position": name, "T_numeric": tn, "T_analytic": ta,
                    "abs_err": abs(tn - ta),
                })
    return rows


def solve_case(k1=1.40, k2=0.25, h1=H1, h2=H2, T_inf2=T2, delta2=0.0, h=0.01):
    mesh = build_chimney_mesh(a=0.40, delta1=0.20, delta2=delta2, h=h)
    A, b = assemble_chimney(mesh, k1=k1, k2=k2, h1=h1, T_inf1=T1, h2=h2, T_inf2=T_inf2)
    T_vec, _, _, _, _ = solve_cg(A, b, tol=1e-11, max_iter=10000)
    m = postprocess(mesh, T_vec, k1=k1, k2=k2, h1=h1, T_inf1=T1, h2=h2, T_inf2=T_inf2)
    return m["T_in_cor"], m["Q_in_trap"]


def run_sensitivity():
    rows = []
    for delta2, label in ((0.0, "单层(原工况)"), (0.04, "外敷40mm")):
        base_T, base_Q = solve_case(delta2=delta2)
        rows.append({"case": label, "param": "基准", "change": "0", "T_in_cor": base_T,
                     "dT": 0.0, "Q": base_Q, "dQ_pct": 0.0})
        params = [("k1", "k1"), ("h1", "h1"), ("h2", "h2")]
        if delta2 > 0:
            params.append(("k2", "k2"))
        for name, _ in params:
            for f in (0.8, 1.2):
                kw = {name: {"k1": 1.40, "k2": 0.25, "h1": H1, "h2": H2}[name] * f}
                T, Q = solve_case(delta2=delta2, **kw)
                rows.append({"case": label, "param": name, "change": f"{(f - 1) * 100:+.0f}%",
                             "T_in_cor": T, "dT": T - base_T, "Q": Q,
                             "dQ_pct": (Q / base_Q - 1) * 100})
        for Tx in (-20.0, 0.0):
            T, Q = solve_case(delta2=delta2, T_inf2=Tx)
            rows.append({"case": label, "param": "T_inf2", "change": f"{Tx:+.0f}C",
                         "T_in_cor": T, "dT": T - base_T, "Q": Q,
                         "dQ_pct": (Q / base_Q - 1) * 100})
    # 不利组合：h1-20%, h2+20%, k1+20%, k2+20%, T_inf2=-20
    worst = {}
    for delta2 in (0.0, 0.04, 0.05, 0.06, 0.07, 0.08):
        T, Q = solve_case(delta2=delta2, k1=1.40 * 1.2, k2=0.25 * 1.2, h1=H1 * 0.8,
                          h2=H2 * 1.2, T_inf2=-20.0)
        worst[f"delta2_{round(delta2 * 1000)}mm"] = {"T_in_cor": T, "Q": Q}
    return rows, worst


def main():
    data_dir = ROOT_DIR / "data"
    slab = run_slab_check()
    save_csv(data_dir / "exp3_slab_validation.csv", slab)
    sens, worst = run_sensitivity()
    save_csv(data_dir / "exp3_sensitivity.csv", sens)
    with (data_dir / "exp3_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"slab": slab, "sensitivity": sens, "worst_case": worst},
                  f, ensure_ascii=False, indent=2)
    for r in slab:
        print(r["delta2_mm"], r["h"], r["position"], f"{r['T_numeric']:.6f}",
              f"{r['T_analytic']:.6f}", f"{r['abs_err']:.2e}", r["cg_iters"])
    for r in sens:
        print(r["case"], r["param"], r["change"], f"{r['T_in_cor']:.2f}", f"{r['dT']:+.2f}",
              f"{r['Q']:.1f}", f"{r['dQ_pct']:+.1f}%")
    print(worst)


if __name__ == "__main__":
    main()
