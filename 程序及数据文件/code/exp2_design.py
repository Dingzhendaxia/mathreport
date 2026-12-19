"""exp2_design.py - 试验二：烟囱温度场诊断、k1 扫描与临界导热系数求根。"""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from exp1_verify import save_fig, setup_plot
from solver import (
    assemble_chimney, bisection, build_chimney_mesh, compute_grad_flux,
    eval_chimney, postprocess, quarter_to_full, save_csv, secant, solve_cg,
)


def estimate_1d_wall(delta1=0.20, k1=1.40, h1=30.0, T_inf1=180.0, h2=25.0, T_inf2=-10.0, perim=3.20):
    """一维平壁串联热阻估算。"""
    R1, Rw1, R2 = 1.0 / h1, delta1 / k1, 1.0 / h2
    R_tot = R1 + Rw1 + R2
    q = (T_inf1 - T_inf2) / R_tot
    return {
        "R_tot": R_tot, "q_1d": q,
        "T_w_in_1d": T_inf1 - q * R1, "T_w_out_1d": T_inf2 + q * R2,
        "Q_1d": q * perim,
    }


def run_exp2(data_dir, fig_dir):
    """执行基准诊断和材料设计，输出图 5–6 和三张数据表。"""
    setup_plot()
    T_dew = 135.0

    est_1d = estimate_1d_wall()
    mesh_base, T_base, m_base = eval_chimney(k1=1.40, delta2=0.0, h=0.01)
    Tg_base, _, _, grad_base, _, _, _ = compute_grad_flux(mesh_base, T_base, k1=1.40)

    y_in = mesh_base["y"][: mesh_base["na"] + 1]
    T_in_prof = Tg_base[: mesh_base["na"] + 1, mesh_base["na"]]
    y_dew, cond_len, cond_pct = dew_region(y_in, T_in_prof, T_dew, mesh_base["a"])
    k1_rows = sweep_k1(mesh_base, data_dir)

    # 在同一网格上求内壁角点温度恰好等于酸露点的导热系数。
    def g_k1(k1_val, mesh=mesh_base):
        na = mesh["na"]
        idx_cor = mesh["node_to_idx"][(na, na)]
        A, b = assemble_chimney(mesh, k1=float(k1_val))
        T_v, _, _, _, _ = solve_cg(A, b, tol=1e-11)
        return float(T_v[idx_cor] - T_dew)

    bis_root, bis_f, bis_it, bis_hist = bisection(g_k1, 0.60, 1.40)
    sec_root, sec_f, sec_it, sec_hist = secant(g_k1, 0.80, 1.00)
    _, _, m_crit = eval_chimney(k1=sec_root, delta2=0.0, h=0.01)

    # 加密网格后重新求根，同时检查原来的临界值是否仍满足要求。
    k_work = round(sec_root, 4)
    grids = [{"h": mesh_base["h"], "N": mesh_base["N"], "k_crit": sec_root,
              "T_at_work_k": g_k1(k_work) + T_dew}]
    for h in [0.005, 0.0025, 0.00125]:
        mesh = build_chimney_mesh(h=h)
        root, _, _, _ = secant(lambda k: g_k1(k, mesh), 0.80, 1.00)
        grids.append({"h": h, "N": mesh["N"], "k_crit": root,
                      "T_at_work_k": g_k1(k_work, mesh) + T_dew})

    save_csv(data_dir / "exp2_root_bisection.csv", [{"iter": i, "k1": k, "g_val": gv} for i, k, gv in bis_hist])
    save_csv(data_dir / "exp2_root_secant.csv", [{"iter": i, "k1": k, "g_val": gv} for i, k, gv in sec_hist])

    draw_fig5(fig_dir, mesh_base, Tg_base, grad_base, m_base, est_1d, T_dew, y_dew, y_in, T_in_prof)
    draw_fig6(fig_dir, k1_rows, T_dew, sec_root, bis_hist, sec_hist)

    return {
        "est_1d": est_1d, "metrics_base": m_base,
        "y_dew": y_dew, "cond_len": cond_len, "cond_pct": cond_pct,
        "k1_sweep": k1_rows,
        "critical_k1": {
            "bisection_root": bis_root, "bisection_iters": bis_it, "bisection_g": bis_f,
            "secant_root": sec_root, "secant_iters": sec_it, "secant_g": sec_f,
            "metrics_crit": m_crit, "k_work": k_work, "grids": grids,
        },
    }


def draw_fig5(fig_dir, mesh_base, Tg_base, grad_base, m_base, est_1d, T_dew, y_dew, y_in, T_in_prof):
    """图 5：基准温度场、内壁温度与温度梯度。"""
    plt.rcParams["hatch.linewidth"] = 0.35
    fig, (ax_f, ax_p, ax_g) = plt.subplots(1, 3, figsize=(11.4, 3.65))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.16, wspace=0.30)

    # (a) 全截面等温线（纯黑白，稀疏等温线以突出 135°C 酸露点线）
    Xf, Yf, Tf = quarter_to_full(mesh_base, Tg_base)
    cs = ax_f.contour(Xf, Yf, Tf, levels=[50, 100], colors="#000000", linewidths=0.75)
    ax_f.clabel(cs, inline=True, fontsize=7.2, fmt="%d",
                manual=[(-0.56, 0.0), (-0.48, 0.0)])
    cs_dew = ax_f.contour(Xf, Yf, Tf, levels=[T_dew], colors="#000000", linewidths=1.35, linestyles="--", zorder=5)
    ax_f.clabel(cs_dew, inline=True, fontsize=7.2, fmt="%d", manual=[(0.0, 0.425)])

    ax_f.add_patch(Rectangle((-0.40, -0.40), 0.80, 0.80, facecolor="white", edgecolor="#000000", lw=1.35, zorder=4))
    ax_f.add_patch(Rectangle((-0.60, -0.60), 1.20, 1.20, facecolor="none", edgecolor="#000000", lw=1.00, zorder=5))
    ax_f.plot(0.40, 0.40, "o", color="#000000", mfc="white", mew=1.25, ms=4.8, zorder=7)
    ax_f.set_aspect("equal")
    ax_f.set_xlim(-0.66, 0.66)
    ax_f.set_ylim(-0.66, 0.66)
    ax_f.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    ax_f.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    ax_f.set_xlabel("$x\\;(\\mathrm{m})$")
    ax_f.set_ylabel("$y\\;(\\mathrm{m})$")
    ax_f.set_title("(a)")

    # (b) 内壁沿程温度分布（纯黑白统一线宽 lw=1.35，直角黑框图例）
    ax_p.plot(y_in, T_in_prof, "-", color="#000000", lw=1.35, label="二维数值解 $T(a, y)$")
    ax_p.axhline(est_1d["T_w_in_1d"], color="#000000", ls="-.", lw=1.35, label="一维平壁估算")
    ax_p.axhline(T_dew, color="#000000", ls="--", lw=1.35, label="酸露点 ($135\\,^\\circ\\mathrm{C}$)")
    ax_p.axvspan(y_dew, mesh_base["a"], facecolor="none", edgecolor="#000000",
                 hatch="////", lw=0.45, zorder=1, label="结露风险区")
    ax_p.plot([y_dew, 0.40], [T_dew, m_base["T_in_cor"]], "o", color="#000000",
              ms=4.8, mfc="white", mew=1.25, zorder=7)
    ax_p.set_xlabel("内壁坐标 $y\\;(\\mathrm{m})$")
    ax_p.set_ylabel("内壁温度 $T\\;(^\\circ\\mathrm{C})$")
    ax_p.set_title("(b)")
    ax_p.set_xlim(0.0, 0.41)
    ax_p.set_ylim(119, 155)
    ax_p.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_p.grid(True, which="major")
    leg_p = ax_p.legend(loc="lower left", bbox_to_anchor=(0.05, 0.06),
                        frameon=True, fancybox=False, edgecolor="#000000",
                        facecolor="white", framealpha=1.0, fontsize=7.8)
    leg_p.get_frame().set_linewidth(0.70)

    # (c) 1/4 域温度梯度幅值等值线（纯黑白）
    Xg, Yg = np.meshgrid(mesh_base["x"], mesh_base["y"])
    csg = ax_g.contour(Xg, Yg, grad_base, levels=[150, 300, 450, 600, 750, 900],
                       colors="#000000", linewidths=0.80)
    ax_g.clabel(csg, inline=True, fontsize=7.0, fmt="%d",
                manual=[(0.55, 0.54), (0.51, 0.48), (0.48, 0.42), (0.36, 0.46)])
    ax_g.add_patch(Rectangle((0, 0), 0.40, 0.40, facecolor="white", edgecolor="#000000", lw=1.35, zorder=4))
    ax_g.plot(m_base["max_grad_x"], m_base["max_grad_y"], "*", color="#000000",
              ms=7.5, zorder=7)
    ax_g.set_aspect("equal")
    ax_g.set_xlim(0, 0.60)
    ax_g.set_ylim(0, 0.60)
    ax_g.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_g.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax_g.set_xlabel("$x\\;(\\mathrm{m})$")
    ax_g.set_ylabel("$y\\;(\\mathrm{m})$")
    ax_g.set_title("(c)")
    save_fig(fig, fig_dir, "fig5_baseline_field")


def draw_fig6(fig_dir, k1_rows, T_dew, sec_root, bis_hist, sec_hist):
    """图 6：导热系数扫描与两种求根方法的残差。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.00))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.91, bottom=0.15, wspace=0.33)
    k1_arr = np.array([r["k1"] for r in k1_rows])
    Tcor_k1 = np.array([r["T_in_cor"] for r in k1_rows])
    Q_k1 = np.array([r["Q_in_trap"] for r in k1_rows])

    ax1.tick_params(right=False)
    l1 = ax1.plot(k1_arr, Tcor_k1, "o-", color="#000000", lw=1.35, ms=4.4,
                  mfc="white", mew=1.20, zorder=5, label="内部角点温度 $T_{\\mathrm{in,cor}}$")
    l2 = ax1.axhline(T_dew, color="#000000", ls="-.", lw=1.35, zorder=4, label="酸露点 ($135\\,^\\circ\\mathrm{C}$)")
    lr = ax1.plot(sec_root, T_dew, "*", color="#000000", ms=8.5, zorder=8,
                  label="临界点 $k_{1,\\max}$")
    risk_x = np.r_[sec_root, k1_arr[k1_arr > sec_root]]
    risk_t = np.r_[T_dew, Tcor_k1[k1_arr > sec_root]]
    risk = ax1.fill_between(risk_x, risk_t, T_dew, facecolor="none", edgecolor="#000000",
                            hatch="////", lw=0.45, zorder=1, label="结露风险区")
    ax1.set_xlim(0.57, 2.03)
    ax1.set_xlabel("耐火砖导热系数 $k_1\\;(\\mathrm{W/(m\\cdot K)})$")
    ax1.set_ylabel("内部角点温度 $T_{\\mathrm{in,cor}}\\;(^\\circ\\mathrm{C})$", color="#000000")
    ax1.set_ylim(113, 157)
    ax1.grid(True, which="major")

    ax1_r = ax1.twinx()
    ax1_r.tick_params(axis="y", direction="in", colors="#000000", labelcolor="#000000")
    l3 = ax1_r.plot(k1_arr, Q_k1, "s--", color="#000000", lw=1.35, ms=4.2,
                    mfc="white", mew=1.20, zorder=5, label="单位高度散热量 $Q$")
    ax1_r.set_ylabel("单位高度散热量 $Q\\;(\\mathrm{W/m})$", color="#000000")
    ax1_r.set_ylim(1300, 5200)
    lines1 = l1 + l3 + [l2] + lr + [risk]
    labels1 = [h.get_label() for h in lines1]
    leg1 = ax1_r.legend(lines1, labels1, loc="upper center", bbox_to_anchor=(0.50, 0.96),
                        ncol=2, frameon=True, fancybox=False, edgecolor="#000000",
                        facecolor="white", framealpha=1.0, fontsize=7.6,
                        columnspacing=1.0, labelspacing=0.30)
    leg1.get_frame().set_linewidth(0.70)
    ax1.set_title("(a)")

    it_b, g_b = [h[0] for h in bis_hist], [max(abs(h[2]), 1e-12) for h in bis_hist]
    it_s, g_s = [h[0] - 1 for h in sec_hist[1:]], [max(abs(h[2]), 1e-12) for h in sec_hist[1:]]
    ax2.semilogy(it_b, g_b, "o--", ms=4.4, lw=1.35, color="#000000", mfc="white", mew=1.20,
                 label="二分法")
    ax2.semilogy(it_s, g_s, "s-", ms=4.4, lw=1.35, color="#000000", mfc="white", mew=1.20,
                 label="割线法")
    ax2.axhline(1e-8, color="#000000", ls=":", lw=1.35, label="目标容差 $10^{-8}\\,^\\circ\\mathrm{C}$")
    ax2.set_xlim(0, 20.6)
    ax2.set_xticks(range(0, 21, 2))
    ax2.set_ylim(1e-10, 20.0)
    ax2.set_xlabel("求根迭代步数")
    ax2.set_ylabel("残差 $|g(k_1)|\\;(^\\circ\\mathrm{C})$")
    ax2.set_title("(b)")
    leg2 = ax2.legend(loc="upper right", bbox_to_anchor=(0.95, 0.94),
                      frameon=True, fancybox=False, edgecolor="#000000",
                      facecolor="white", framealpha=1.0, fontsize=8.0)
    leg2.get_frame().set_linewidth(0.70)
    ax2.grid(True, which="major")
    save_fig(fig, fig_dir, "fig6_param_sweep_and_root_layout")


def dew_region(y_in, T_in_prof, T_dew, half_width):
    """沿半边内壁由中点走向角点，线性插值求首次达到露点的位置。"""
    idx_below = np.flatnonzero(T_in_prof <= T_dew)
    if not idx_below.size:
        return half_width, 0.0, 0.0
    i = int(idx_below[0])
    if i == 0:
        return 0.0, half_width, 100.0

    fraction = (T_dew - T_in_prof[i - 1]) / (T_in_prof[i] - T_in_prof[i - 1])
    y_dew = float(y_in[i - 1] + fraction * (y_in[i] - y_in[i - 1]))
    cond_len = float(half_width - y_dew)
    return y_dew, cond_len, cond_len / half_width * 100.0


def sweep_k1(mesh_base, data_dir):
    """固定网格与边界条件，扫描 15 个耐火砖导热系数。"""
    k1_rows = []
    for k1_val in np.linspace(0.60, 2.00, 15):
        A, b = assemble_chimney(mesh_base, k1=float(k1_val))
        T_v, _, _, _, _ = solve_cg(A, b, tol=1e-11)
        m = postprocess(mesh_base, T_v, k1=float(k1_val))
        na = mesh_base["na"]
        m["T_in_min"] = min(T_v[mesh_base["node_to_idx"][(na, j)]] for j in range(na + 1))
        m["k1"] = float(k1_val)
        k1_rows.append(m)
    save_csv(data_dir / "exp2_sweep_k1.csv", k1_rows)
    return k1_rows
