"""exp1_verify.py - 试验一：解析解收敛阶、烟囱网格无关性、求解器性能与假收敛检验。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from solver import (
    analyze_matrix, assemble_chimney, assemble_rect_laplace, build_chimney_mesh,
    postprocess, richardson, save_csv, solve_cg, solve_gauss_seidel, solve_gepp,
    solve_jacobi, solve_scipy,
)

COLORS = {"navy": "#1D3557", "steel": "#3A7CA5", "crimson": "#B22222", "teal": "#2A7F62", "amber": "#C87528", "slate": "#5C6B73"}


def setup_plot():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STSong", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "axes.unicode_minus": False, "font.size": 10.0,
        "axes.titlesize": 10.6, "axes.labelsize": 9.8, "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8, "legend.fontsize": 8.2, "xtick.direction": "in",
        "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "axes.linewidth": 0.85, "grid.color": "#CBD5E1", "grid.linestyle": "--",
        "grid.linewidth": 0.55, "grid.alpha": 0.55, "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1", "legend.fancybox": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_fig(fig, fig_dir, stem):
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", labelcolor="black")
        for label in (ax.title, ax.xaxis.label, ax.yaxis.label,
                      ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()):
            label.set_color("black")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_exp1(data_dir, fig_dir):
    setup_plot()

    # 1. 单位方板光滑解析解二阶收敛验证
    T_ex_fn = lambda x, y: 100.0 + 400.0 * np.sin(np.pi * x) * np.sinh(np.pi * y) / np.sinh(np.pi)
    smooth_rows = []
    for n in [10, 20, 40, 80]:
        A, b, xg, yg = assemble_rect_laplace(n, lambda x, y: float(T_ex_fn(x, y)))
        T_num, _, _, _, _ = solve_cg(A, b, tol=1e-13)
        Xi, Yi = np.meshgrid(xg[1:-1], yg[1:-1])
        err = np.abs(T_num - T_ex_fn(Xi, Yi).ravel())
        smooth_rows.append({
            "n": n, "h": 1.0 / n, "N": (n - 1) ** 2,
            "e_inf": float(np.max(err)), "p_inf": float("nan"),
            "e_l2": float(np.sqrt(np.mean(err**2))), "p_l2": float("nan"),
        })
    for k in range(1, len(smooth_rows)):
        smooth_rows[k]["p_inf"] = float(np.log2(smooth_rows[k - 1]["e_inf"] / smooth_rows[k]["e_inf"]))
        smooth_rows[k]["p_l2"] = float(np.log2(smooth_rows[k - 1]["e_l2"] / smooth_rows[k]["e_l2"]))
    save_csv(data_dir / "exp1_smooth_convergence.csv", smooth_rows)

    # 2. 烟囱四级加密网格无关性与全局能量守恒
    grid_rows, A_spy = [], None
    for h in [0.04, 0.02, 0.01, 0.005]:
        mesh = build_chimney_mesh(h=h)
        A, b = assemble_chimney(mesh)
        if abs(h - 0.04) < 1e-9:
            A_spy = A.copy()
        props = analyze_matrix(A)
        T_cg, it_cg, _, _, _ = solve_cg(A, b, tol=1e-12, max_iter=15000)
        T_ref, _, _, _ = solve_scipy(A, b)
        m = postprocess(mesh, T_cg)
        grid_rows.append({
            "h": h, "N": mesh["N"], "nnz": props["nnz"], "half_bw": props["half_bw"],
            "sym_err": props["sym_err"], "cond2": props["cond2"],
            "rho_J": props.get("rho_J", float("nan")), "rho_GS": props.get("rho_GS", float("nan")),
            "T_in_mid": m["T_in_mid"], "T_in_cor": m["T_in_cor"],
            "T_out_mid": m["T_out_mid"], "T_out_cor": m["T_out_cor"],
            "Q_in_trap": m["Q_in_trap"], "delta_Q_trap": m["delta_Q_trap"],
            "delta_Q_simp": m["delta_Q_simp"], "diag_sym_err": m["diag_sym_err"],
            "diff_vs_scipy": float(np.max(np.abs(T_cg - T_ref))), "cg_iters": it_cg,
        })
    p_Tcor, Tcor_ext = richardson(grid_rows[1]["T_in_cor"], grid_rows[2]["T_in_cor"], grid_rows[3]["T_in_cor"])
    p_Q, Q_ext = richardson(grid_rows[1]["Q_in_trap"], grid_rows[2]["Q_in_trap"], grid_rows[3]["Q_in_trap"])
    save_csv(data_dir / "exp1_grid_independence.csv", grid_rows)

    # 3. 线性求解器对比 (N=561 与 N=2121)
    mesh_mid = build_chimney_mesh(h=0.02)
    A_mid, b_mid = assemble_chimney(mesh_mid)
    props_561 = analyze_matrix(A_mid)
    idx_cor = mesh_mid["node_to_idx"][(mesh_mid["na"], mesh_mid["na"])]

    x_ref_m, _, dt_ref_m, res_ref_m = solve_scipy(A_mid, b_mid)
    x_gepp_m, _, dt_gepp_m, res_gepp_m = solve_gepp(A_mid, b_mid)
    x_jac_m, it_jac_m, dt_jac_m, res_jac_m, hist_jac = solve_jacobi(A_mid, b_mid, tol=1e-10, record=True)
    x_gs_m, it_gs_m, dt_gs_m, res_gs_m, hist_gs = solve_gauss_seidel(A_mid, b_mid, tol=1e-10, record=True)
    x_cg_m, it_cg_m, dt_cg_m, res_cg_m, hist_cg = solve_cg(A_mid, b_mid, tol=1e-10, record=True)

    solver_rows_561 = []
    for name, x, it, dt, res in [
        ("GEPP", x_gepp_m, 1, dt_gepp_m, res_gepp_m),
        ("Jacobi", x_jac_m, it_jac_m, dt_jac_m, res_jac_m),
        ("Gauss-Seidel", x_gs_m, it_gs_m, dt_gs_m, res_gs_m),
        ("CG", x_cg_m, it_cg_m, dt_cg_m, res_cg_m),
        ("SciPy-spsolve", x_ref_m, 1, dt_ref_m, res_ref_m),
    ]:
        solver_rows_561.append({
            "method": name, "N": mesh_mid["N"], "iterations": it,
            "elapsed_ms": dt * 1000.0, "rel_res_inf": res,
            "max_diff_vs_scipy": float(np.max(np.abs(x - x_ref_m))),
            "T_in_cor": float(x[idx_cor]),
        })
    save_csv(data_dir / "exp1_solvers_N561.csv", solver_rows_561)

    mesh_f = build_chimney_mesh(h=0.01)
    Af, bf = assemble_chimney(mesh_f)
    x_ref_f, _, dt_ref_f, res_ref_f = solve_scipy(Af, bf)
    x_gepp_f, _, dt_gepp_f, res_gepp_f = solve_gepp(Af, bf)
    x_cg_f, it_cg_f, dt_cg_f, res_cg_f, _ = solve_cg(Af, bf, tol=1e-10)
    solver_rows_2121 = [
        {"method": name, "N": mesh_f["N"], "iterations": it, "elapsed_ms": dt * 1000.0,
         "rel_res_inf": res, "max_diff_vs_scipy": float(np.max(np.abs(x - x_ref_f)))}
        for name, x, it, dt, res in [
            ("GEPP", x_gepp_f, 1, dt_gepp_f, res_gepp_f),
            ("CG", x_cg_f, it_cg_f, dt_cg_f, res_cg_f),
            ("SciPy-spsolve", x_ref_f, 1, dt_ref_f, res_ref_f),
        ]
    ]
    save_csv(data_dir / "exp1_solvers_N2121.csv", solver_rows_2121)

    # 4. 迭代容差与假收敛试验 (N=561, 以 SciPy 精确解为基准)
    tol_rows = []
    for mode, tvals in [("step_diff", [1e-4, 1e-6, 1e-8]), ("rel_res", [1e-4, 1e-10])]:
        for tv in tvals:
            xj, itj, _, resj, _ = solve_jacobi(A_mid, b_mid, tol=tv, stop_mode=mode)
            tol_rows.append({
                "solver": "Jacobi", "criterion": mode, "tol": tv, "iterations": itj,
                "true_err_inf": float(np.max(np.abs(xj - x_ref_m))),
                "T_in_cor_err": abs(float(xj[idx_cor] - x_ref_m[idx_cor])),
                "rel_res_inf": resj,
            })
    for tv in [1e-4, 1e-6, 1e-8, 1e-10]:
        xc, itc, _, resc, _ = solve_cg(A_mid, b_mid, tol=tv)
        tol_rows.append({
            "solver": "CG", "criterion": "rel_res", "tol": tv, "iterations": itc,
            "true_err_inf": float(np.max(np.abs(xc - x_ref_m))),
            "T_in_cor_err": abs(float(xc[idx_cor] - x_ref_m[idx_cor])),
            "rel_res_inf": resc,
        })
    save_csv(data_dir / "exp1_false_convergence.csv", tol_rows)

    # ---------- 图 3：二阶空间收敛阶验证 & 系数矩阵稀疏结构 ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    hs = np.array([r["h"] for r in smooth_rows])
    einf = np.array([r["e_inf"] for r in smooth_rows])
    el2 = np.array([r["e_l2"] for r in smooth_rows])

    ax1.loglog(hs, einf, "o-", color=COLORS["navy"], lw=2.0, ms=6.0, label=f"$L_\\infty$ 误差 ($p_\\infty={smooth_rows[-1]['p_inf']:.3f}$)")
    ax1.loglog(hs, el2, "s-", color=COLORS["teal"], lw=2.0, ms=5.6, label=f"$L_2$ 误差 ($p_{{L_2}}={smooth_rows[-1]['p_l2']:.3f}$)")
    h_ref = np.array([hs[-1], hs[0]])
    ax1.loglog(h_ref, el2[-1] * 0.55 * (h_ref / h_ref[0]) ** 2, "k:", lw=1.4, label="理论二阶斜率 $O(h^2)$")
    t0, t1 = 0.025, 0.0125
    y0, y1 = el2[-1] * 0.55 * (t0 / h_ref[0]) ** 2, el2[-1] * 0.55 * (t1 / h_ref[0]) ** 2
    ax1.plot([t0, t0, t1], [y0, y1, y1], color="#334155", lw=1.0)
    ax1.text(0.0265, (y0 * y1) ** 0.5, "$2$", fontsize=8.4, color="#334155", ha="right", va="center")
    ax1.text((t0 * t1) ** 0.5, y1 * 0.82, "$1$", fontsize=8.4, color="#334155", ha="center", va="top")
    ax1.invert_xaxis()
    ax1.set_xticks(hs); ax1.set_xticklabels(["0.10", "0.05", "0.025", "0.0125"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_ylim(2.5e-3, 3.0)
    ax1.set_xlabel("网格步长 $h\\;(\\mathrm{m})$（向右加密）")
    ax1.set_ylabel("离散误差 ($^\\circ\\mathrm{C}$)")
    ax1.set_title("(a) 光滑解析解空间收敛阶验证")
    ax1.legend(loc="lower left", frameon=True, framealpha=1)
    ax1.grid(True, which="major")

    ax2.spy(A_spy, markersize=2.5, color=COLORS["navy"])
    ax2.xaxis.tick_bottom(); ax2.xaxis.set_label_position("bottom"); ax2.tick_params(top=True, right=True)
    ax2.set_xticks([0, 30, 60, 90, 120, 150]); ax2.set_yticks([0, 30, 60, 90, 120, 150])
    r0, r3 = grid_rows[0], grid_rows[-1]
    ax2.set_title(f"(b) 系数矩阵 $A$ 稀疏带状结构 ($h=0.04\\,\\mathrm{{m}},\\; N={r0['N']}$)")
    ax2.set_xlabel("列索引 $j$"); ax2.set_ylabel("行索引 $i$")
    ax2.text(
        0.97, 0.96,
        f"非零元 $\\mathrm{{nnz}}={r0['nnz']}$ (稠密度 {r0['nnz']/(r0['N']**2)*100:.2f}%)\n"
        f"半带宽 $b_w={r0['half_bw']}$，对称误差 $\\|A-A^T\\|_\\infty=0$\n"
        f"$\\kappa_2(A)$: {r0['cond2']:.1f} ($h=0.04$) $\\to$ {r3['cond2']:.0f} ($h=0.005$)",
        transform=ax2.transAxes, fontsize=8.0, color=COLORS["navy"], ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
    )
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_convergence_and_sparsity")

    # ---------- 图 4：求解器残差收敛曲线 & 假收敛误差放大对比 ----------
    fig = plt.figure(figsize=(11.5, 4.5))
    ax1 = fig.add_axes([.085, .16, .38, .75])
    ax2 = fig.add_axes([.565, .16, .38, .75])
    for name, hist, col, lw in [
        (f"Jacobi ({len(hist_jac)} 步)", hist_jac, COLORS["slate"], 1.8),
        (f"Gauss-Seidel ({len(hist_gs)} 步)", hist_gs, COLORS["steel"], 1.9),
        (f"CG ({len(hist_cg)} 步)", hist_cg, COLORS["crimson"], 2.2),
    ]:
        ax1.semilogy(np.arange(1, len(hist) + 1), hist, color=col, lw=lw, label=name)
    ax1.axhline(1e-10, color="#222222", ls=":", lw=1.1, label="收敛阈值 $\\varepsilon=10^{-10}$")
    ax1.add_patch(Rectangle((0, 1e-11), 200, 2.0, facecolor="none", edgecolor="#94A3B8", ls="--", lw=0.85))
    ax1.set_xlim(0, 1950); ax1.set_ylim(1e-11, 2.5)
    ax1.set_xlabel("迭代步数 $k$")
    ax1.set_ylabel("相对残差 $\\|A\\mathbf{T}^{(k)}-\\mathbf{b}\\|_\\infty / \\|\\mathbf{b}\\|_\\infty$")
    ax1.set_title("(a) 迭代求解器残差收敛历程 ($N=561$)")
    ax1.grid(True, which="major")

    ax_z = ax1.inset_axes([.61, .52, .36, .37])
    for hist, col, lw in [(hist_jac, COLORS["slate"], 1.5), (hist_gs, COLORS["steel"], 1.6), (hist_cg, COLORS["crimson"], 1.9)]:
        ax_z.semilogy(np.arange(1, len(hist) + 1), hist, color=col, lw=lw)
    ax_z.axhline(1e-10, color="#222222", ls=":", lw=0.9)
    ax_z.set_xlim(0, 200); ax_z.set_ylim(1e-11, 2.0); ax_z.set_title("前 200 步放大", fontsize=8.0, pad=2)
    ax_z.tick_params(labelsize=7.3); ax_z.grid(True, which="major")
    ax_z.set_xticks([0, 50, 100, 150, 200])
    ax_z.set_yticks([1, 1e-3, 1e-6, 1e-9])
    ax_z.tick_params(top=False, right=False)

    # 右图：真实代数误差 vs 停机容差
    j_step = [r for r in tol_rows if r["solver"] == "Jacobi" and r["criterion"] == "step_diff"]
    j_res = [r for r in tol_rows if r["solver"] == "Jacobi" and r["criterion"] == "rel_res"]
    c_res = [r for r in tol_rows if r["solver"] == "CG"]
    ax2.loglog([r["tol"] for r in j_step], [r["true_err_inf"] for r in j_step], "o--", color=COLORS["amber"], lw=1.9, ms=5.8, label="Jacobi 步差判据 $\\|\\Delta\\mathbf{T}\\|_\\infty < \\varepsilon$（假收敛）")
    ax2.loglog([r["tol"] for r in j_res], [r["true_err_inf"] for r in j_res], "s-", color=COLORS["steel"], lw=1.8, ms=5.4, label="Jacobi 相对残差判据")
    ax2.loglog([r["tol"] for r in c_res], [r["true_err_inf"] for r in c_res], "^-", color=COLORS["crimson"], lw=2.0, ms=5.8, label="CG 相对残差判据")
    t_line = np.array([1e-10, 1e-4])
    ax2.loglog(t_line, t_line, "k:", lw=1.2, label="参考线 $\\|\\mathbf{e}\\|_\\infty = \\varepsilon$")
    ax2.invert_xaxis()
    ax2.set_xlabel("停机容差 $\\varepsilon$")
    ax2.set_ylabel("真实最大代数误差 $\\|\\mathbf{T}-\\mathbf{T}^*\\|_\\infty\\;(^\\circ\\mathrm{C})$")
    ax2.set_title("(b) 停机准则与容差对真实代数误差的影响")
    ax2.grid(True, which="major")
    ax1.legend(loc="lower left", bbox_to_anchor=(.17, .75), fontsize=7.8, borderaxespad=0, framealpha=1)
    ax2.legend(loc="lower left", bbox_to_anchor=(.02, .02), fontsize=7.8, borderaxespad=0, framealpha=1)
    save_fig(fig, fig_dir, "fig4_solvers_comparison")

    return {
        "smooth": smooth_rows,
        "grid_rows": grid_rows,
        "richardson": {"p_T_in_cor": p_Tcor, "T_in_cor_ext": Tcor_ext, "p_Q": p_Q, "Q_ext": Q_ext},
        "props_561": props_561,
        "solvers_561": solver_rows_561,
        "solvers_2121": solver_rows_2121,
        "tol_rows": tol_rows,
    }
