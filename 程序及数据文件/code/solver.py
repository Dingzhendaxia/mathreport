"""solver.py - 面向过程的烟囱二维稳态导热离散、求解器与后处理函数库。"""

import csv
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve


# %% 计算域、方程组装与网格映射
def build_chimney_mesh(a=0.40, delta1=0.20, delta2=0.0, h=0.02):
    """生成 1/4 对称 L 型域均匀正交网格（返回普通字典）。"""
    b = a + delta1
    c = b + delta2
    na, nb, nc = int(round(a / h)), int(round(b / h)), int(round(c / h))
    if abs(na * h - a) > 1e-9 or abs(nb * h - b) > 1e-9 or abs(nc * h - c) > 1e-9:
        raise ValueError(f"几何尺寸 a={a}, b={b}, c={c} 必须为步长 h={h} 的整数倍")

    node_to_idx = {}
    idx_to_node = []
    for j in range(nc + 1):
        for i in range(nc + 1):
            if i < na and j < na:
                continue
            node_to_idx[(i, j)] = len(idx_to_node)
            idx_to_node.append((i, j))

    coords = np.linspace(0.0, c, nc + 1)
    return {
        "a": a, "b": b, "c": c, "h": h,
        "na": na, "nb": nb, "nc": nc, "N": len(idx_to_node),
        "node_to_idx": node_to_idx, "idx_to_node": idx_to_node,
        "x": coords, "y": coords,
    }


def is_active(mesh, i, j):
    nc, na = mesh["nc"], mesh["na"]
    return (0 <= i <= nc) and (0 <= j <= nc) and not (i < na and j < na)


def cell_k(mesh, ci, cj, k1, k2):
    nc, na, nb = mesh["nc"], mesh["na"], mesh["nb"]
    if ci < 0 or cj < 0 or ci >= nc or cj >= nc or (ci < na and cj < na):
        return 0.0
    return k1 if (ci < nb and cj < nb) else k2


def assemble_chimney(mesh, k1=1.40, k2=0.25, h1=30.0, T_inf1=180.0, h2=25.0, T_inf2=-10.0):
    """基于顶点中心控制体积热平衡组装 SPD 稀疏线性系统 A*T = b。"""
    N, h, na, nc = mesh["N"], mesh["h"], mesh["na"], mesh["nc"]
    n2i = mesh["node_to_idx"]
    rows, cols, vals = [], [], []
    b = np.zeros(N, dtype=float)

    for u, (i, j) in enumerate(mesh["idx_to_node"]):
        diag = 0.0
        nbrs = [
            (i + 1, j, 0.5 * (cell_k(mesh, i, j - 1, k1, k2) + cell_k(mesh, i, j, k1, k2))),
            (i - 1, j, 0.5 * (cell_k(mesh, i - 1, j - 1, k1, k2) + cell_k(mesh, i - 1, j, k1, k2))),
            (i, j + 1, 0.5 * (cell_k(mesh, i - 1, j, k1, k2) + cell_k(mesh, i, j, k1, k2))),
            (i, j - 1, 0.5 * (cell_k(mesh, i - 1, j - 1, k1, k2) + cell_k(mesh, i, j - 1, k1, k2))),
        ]
        for ni, nj, g in nbrs:
            if g > 0.0 and is_active(mesh, ni, nj):
                diag += g
                rows.append(u)
                cols.append(n2i[(ni, nj)])
                vals.append(-g)

        len_in = 0.0
        if i == na and j <= na:
            len_in += (0.5 * h if j > 0 else 0.0) + (0.5 * h if j < na else 0.0)
        if j == na and i <= na:
            len_in += (0.5 * h if i > 0 else 0.0) + (0.5 * h if i < na else 0.0)
        if len_in > 0.0:
            diag += h1 * len_in
            b[u] += h1 * len_in * T_inf1

        len_out = 0.0
        if i == nc:
            len_out += (0.5 * h if j > 0 else 0.0) + (0.5 * h if j < nc else 0.0)
        if j == nc:
            len_out += (0.5 * h if i > 0 else 0.0) + (0.5 * h if i < nc else 0.0)
        if len_out > 0.0:
            diag += h2 * len_out
            b[u] += h2 * len_out * T_inf2

        rows.append(u)
        cols.append(u)
        vals.append(diag)

    return sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr(), b


def assemble_rect_laplace(n, bc_func):
    """组装单位方板 [0,1]^2 上 Laplace 方程五点中心差分 Dirichlet 线性系统。"""
    h = 1.0 / n
    m = n - 1
    N = m * m
    c = 1.0 / (h * h)
    coords = np.linspace(0.0, 1.0, n + 1)
    rows, cols, vals = [], [], []
    b = np.zeros(N, dtype=float)

    for iy in range(1, m + 1):
        y = coords[iy]
        for ix in range(1, m + 1):
            x = coords[ix]
            u = (iy - 1) * m + (ix - 1)
            rows.append(u); cols.append(u); vals.append(4.0 * c)
            for dx, dy, bx, by in [(-1, 0, 0.0, y), (1, 0, 1.0, y), (0, -1, x, 0.0), (0, 1, x, 1.0)]:
                nx, ny = ix + dx, iy + dy
                if 1 <= nx <= m and 1 <= ny <= m:
                    rows.append(u); cols.append((ny - 1) * m + (nx - 1)); vals.append(-c)
                else:
                    b[u] += c * bc_func(bx, by)

    return sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr(), b, coords, coords


def vec_to_grid(mesh, T_vec):
    grid = np.full((mesh["nc"] + 1, mesh["nc"] + 1), np.nan, dtype=float)
    for u, (i, j) in enumerate(mesh["idx_to_node"]):
        grid[j, i] = T_vec[u]
    return grid


def quarter_to_full(mesh, T_q):
    """将 1/4 对称域温度场镜像拼装为 [-c, c]^2 全截面。"""
    top = np.hstack([T_q[:, :0:-1], T_q])
    T_full = np.vstack([top[:0:-1, :], top])
    c_arr = np.linspace(-mesh["c"], mesh["c"], 2 * mesh["nc"] + 1)
    X_full, Y_full = np.meshgrid(c_arr, c_arr)
    return X_full, Y_full, T_full


def rel_res_inf(A, x, b):
    bn = max(float(np.linalg.norm(b, ord=np.inf)), 1e-30)
    return float(np.linalg.norm(b - A @ x, ord=np.inf)) / bn


# %% 线性方程组求解与矩阵分析
def solve_gepp(A, b):
    """列主元高斯消元法（GEPP）。"""
    t0 = time.perf_counter()
    U = A.toarray().astype(float, copy=True) if sparse.issparse(A) else np.array(A, dtype=float, copy=True)
    y = np.array(b, dtype=float, copy=True)
    n = len(y)
    for k in range(n - 1):
        piv = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[piv, k]) < 1e-15:
            raise np.linalg.LinAlgError(f"GEPP 第 {k} 步主元过小")
        if piv != k:
            U[[k, piv], k:] = U[[piv, k], k:]
            y[k], y[piv] = y[piv], y[k]
        fac = U[k + 1:, k] / U[k, k]
        U[k + 1:, k] = 0.0
        U[k + 1:, k + 1:] -= np.outer(fac, U[k, k + 1:])
        y[k + 1:] -= fac * y[k]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - float(np.dot(U[i, i + 1:], x[i + 1:]))) / U[i, i]
    return x, 1, time.perf_counter() - t0, rel_res_inf(A, x, b)


def solve_jacobi(A, b, tol=1e-10, max_iter=30000, stop_mode="rel_res", record=False):
    """ Jacobi 迭代法，支持相对残差或步差停机准则。"""
    A_csr = A.tocsr() if sparse.issparse(A) else sparse.csr_matrix(A)
    x = np.zeros(len(b), dtype=float)
    inv_d = 1.0 / A_csr.diagonal()
    bn = max(float(np.linalg.norm(b, ord=np.inf)), 1e-30)
    hist = []
    t0 = time.perf_counter()
    it = 0
    for it in range(1, max_iter + 1):
        x_new = x + inv_d * (b - A_csr @ x)
        step = float(np.linalg.norm(x_new - x, ord=np.inf))
        x = x_new
        res = float(np.linalg.norm(b - A_csr @ x, ord=np.inf)) / bn if (stop_mode == "rel_res" or record) else 0.0
        if record:
            hist.append(res)
        if (step if stop_mode == "step_diff" else res) < tol:
            break
    return x, it, time.perf_counter() - t0, rel_res_inf(A_csr, x, b), hist


def solve_gauss_seidel(A, b, tol=1e-10, max_iter=20000, record=False):
    """ Gauss-Seidel 迭代法（按 CSR 行直接前代扫描）。"""
    A_csr = A.tocsr() if sparse.issparse(A) else sparse.csr_matrix(A)
    n = len(b)
    x_list = [0.0] * n
    b_list = b.tolist()
    indptr, indices, data = A_csr.indptr, A_csr.indices, A_csr.data
    diag_inv, row_cols, row_vals = [0.0] * n, [], []
    for i in range(n):
        cs, vs, dv = [], [], 0.0
        for p in range(int(indptr[i]), int(indptr[i + 1])):
            c, v = int(indices[p]), float(data[p])
            if c == i:
                dv = v
            else:
                cs.append(c); vs.append(v)
        diag_inv[i] = 1.0 / dv
        row_cols.append(cs); row_vals.append(vs)

    bn = max(float(np.linalg.norm(b, ord=np.inf)), 1e-30)
    hist = []
    t0 = time.perf_counter()
    it = 0
    for it in range(1, max_iter + 1):
        for i in range(n):
            s = b_list[i]
            cs, vs = row_cols[i], row_vals[i]
            for k in range(len(cs)):
                s -= vs[k] * x_list[cs[k]]
            x_list[i] = s * diag_inv[i]
        res = float(np.linalg.norm(b - A_csr @ np.asarray(x_list), ord=np.inf)) / bn
        if record:
            hist.append(res)
        if res < tol:
            break
    x = np.asarray(x_list, dtype=float)
    return x, it, time.perf_counter() - t0, rel_res_inf(A_csr, x, b), hist


def solve_cg(A, b, tol=1e-10, max_iter=10000, record=False):
    """稀疏共轭梯度法（CG）。"""
    A_csr = A.tocsr() if sparse.issparse(A) else sparse.csr_matrix(A)
    x = np.zeros(len(b), dtype=float)
    bn = max(float(np.linalg.norm(b, ord=np.inf)), 1e-30)
    r = b - A_csr @ x
    p = r.copy()
    rs_old = float(np.dot(r, r))
    hist = []
    t0 = time.perf_counter()
    it = 0
    if float(np.linalg.norm(r, ord=np.inf)) / bn >= tol:
        for it in range(1, max_iter + 1):
            Ap = A_csr @ p
            alpha = rs_old / float(np.dot(p, Ap))
            x = x + alpha * p
            r = r - alpha * Ap
            res = float(np.linalg.norm(r, ord=np.inf)) / bn
            if record:
                hist.append(res)
            if res < tol:
                break
            rs_new = float(np.dot(r, r))
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        else:
            raise RuntimeError("CG 迭代未收敛")
    return x, it, time.perf_counter() - t0, rel_res_inf(A_csr, x, b), hist


def solve_scipy(A, b):
    A_csr = A.tocsr() if sparse.issparse(A) else sparse.csr_matrix(A)
    t0 = time.perf_counter()
    x = spsolve(A_csr, b)
    return x, 1, time.perf_counter() - t0, rel_res_inf(A_csr, x, b)


def analyze_matrix(A):
    """分析系数矩阵稀疏性、对称性、对角占优性、条件数及迭代谱半径。"""
    A_csr = A.tocsr()
    N, nnz = A_csr.shape[0], int(A_csr.nnz)
    sym_err = float(sparse.linalg.norm(A_csr - A_csr.T, ord=np.inf))
    diag = A_csr.diagonal()
    off_sum = np.asarray(np.abs(A_csr).sum(axis=1)).ravel() - np.abs(diag)
    strict_dd = int(np.sum((diag - off_sum) > 1e-12))
    coo = A_csr.tocoo()
    half_bw = int(np.max(np.abs(coo.row - coo.col)))

    info = {
        "N": N, "nnz": nnz, "density": nnz / (N * N),
        "half_bw": half_bw, "sym_err": sym_err, "strict_dd_rows": strict_dd,
    }
    if N <= 1000:
        Ad = A_csr.toarray()
        eigs = np.linalg.eigvalsh(Ad)
        lam_min, lam_max = float(eigs[0]), float(eigs[-1])
        d_sqrt = np.sqrt(diag)
        B_J = np.eye(N) - (Ad / diag[:, None])
        B_J_sym = (d_sqrt[:, None] * B_J) / d_sqrt[None, :]
        rho_J = float(np.max(np.abs(np.linalg.eigvalsh(B_J_sym))))
        B_GS = -np.linalg.solve(np.tril(Ad), np.triu(Ad, k=1))
        rho_GS = float(np.max(np.abs(np.linalg.eigvals(B_GS))))
        info.update({
            "lam_min": lam_min, "lam_max": lam_max,
            "cond2": lam_max / lam_min, "rho_J": rho_J, "rho_GS": rho_GS,
        })
    else:
        lam_max = float(eigsh(A_csr, k=1, which="LA", return_eigenvectors=False)[0])
        lam_min = float(eigsh(A_csr, k=1, which="SA", return_eigenvectors=False)[0])
        info.update({"lam_min": lam_min, "lam_max": lam_max, "cond2": lam_max / lam_min})
    return info


# %% 数值积分、温度梯度与热量平衡
def trapz_rule(y, h):
    return float(h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])) if len(y) >= 2 else 0.0


def simpson_rule(y, h):
    """复化 Simpson 积分；奇数段时末三区间采用 3/8 Simpson 法则。"""
    m = len(y) - 1
    if m < 2:
        return trapz_rule(y, h)
    if m % 2 == 0:
        return float((h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2])))
    p1 = simpson_rule(y[: m - 2], h) if (m - 3) >= 2 else 0.0
    p2 = (3.0 * h / 8.0) * (y[m - 3] + 3.0 * y[m - 2] + 3.0 * y[m - 1] + y[m])
    return float(p1 + p2)


def compute_grad_flux(mesh, T_vec, k1=1.40, k2=0.25):
    """二阶数值微分求温度梯度与热流矢量（内点中心差分，边界三点单侧差分）。"""
    Tg = vec_to_grid(mesh, T_vec)
    h, nb, nc = mesh["h"], mesh["nb"], mesh["nc"]
    dTdx, dTdy = np.full_like(Tg, np.nan), np.full_like(Tg, np.nan)
    kn = np.full_like(Tg, np.nan)

    for i, j in mesh["idx_to_node"]:
        hl, hr = is_active(mesh, i - 1, j), is_active(mesh, i + 1, j)
        if hl and hr:
            dTdx[j, i] = (Tg[j, i + 1] - Tg[j, i - 1]) / (2.0 * h)
        elif hr:
            dTdx[j, i] = (-3.0 * Tg[j, i] + 4.0 * Tg[j, i + 1] - Tg[j, i + 2]) / (2.0 * h)
        elif hl:
            dTdx[j, i] = (3.0 * Tg[j, i] - 4.0 * Tg[j, i - 1] + Tg[j, i - 2]) / (2.0 * h)

        hd, hu = is_active(mesh, i, j - 1), is_active(mesh, i, j + 1)
        if hd and hu:
            dTdy[j, i] = (Tg[j + 1, i] - Tg[j - 1, i]) / (2.0 * h)
        elif hu:
            dTdy[j, i] = (-3.0 * Tg[j, i] + 4.0 * Tg[j + 1, i] - Tg[j + 2, i]) / (2.0 * h)
        elif hd:
            dTdy[j, i] = (3.0 * Tg[j, i] - 4.0 * Tg[j - 1, i] + Tg[j - 2, i]) / (2.0 * h)

        if nc == nb or (i < nb and j < nb):
            kn[j, i] = k1
        elif (i == nb and j <= nb) or (j == nb and i <= nb):
            kn[j, i] = 0.5 * (k1 + k2)
        else:
            kn[j, i] = k2

    grad_mag = np.hypot(dTdx, dTdy)
    qx, qy = -kn * dTdx, -kn * dTdy
    return Tg, dTdx, dTdy, grad_mag, qx, qy, np.hypot(qx, qy)


def postprocess(mesh, T_vec, k1=1.40, k2=0.25, h1=30.0, T_inf1=180.0, h2=25.0, T_inf2=-10.0):
    """提取特征温度、对角对称误差、内外壁热量积分及梯度的全局极值。"""
    Tg, _, _, grad_mag, _, _, q_mag = compute_grad_flux(mesh, T_vec, k1=k1, k2=k2)
    na, nc, h = mesh["na"], mesh["nc"], mesh["h"]

    q_in_x, q_in_y = h1 * (T_inf1 - Tg[: na + 1, na]), h1 * (T_inf1 - Tg[na, : na + 1])
    q_out_x, q_out_y = h2 * (Tg[: nc + 1, nc] - T_inf2), h2 * (Tg[nc, : nc + 1] - T_inf2)

    Q_in_trap = 4.0 * (trapz_rule(q_in_x, h) + trapz_rule(q_in_y, h))
    Q_out_trap = 4.0 * (trapz_rule(q_out_x, h) + trapz_rule(q_out_y, h))
    Q_in_simp = 4.0 * (simpson_rule(q_in_x, h) + simpson_rule(q_in_y, h))
    Q_out_simp = 4.0 * (simpson_rule(q_out_x, h) + simpson_rule(q_out_y, h))

    pos = np.unravel_index(int(np.nanargmax(grad_mag)), grad_mag.shape)
    return {
        "T_in_mid": float(Tg[0, na]), "T_in_cor": float(Tg[na, na]),
        "T_out_mid": float(Tg[0, nc]), "T_out_cor": float(Tg[nc, nc]),
        "T_min": float(np.nanmin(Tg)), "T_max": float(np.nanmax(Tg)),
        "diag_sym_err": float(np.nanmax(np.abs(Tg - Tg.T))),
        "Q_in_trap": Q_in_trap, "Q_out_trap": Q_out_trap,
        "delta_Q_trap": abs(Q_in_trap - Q_out_trap) / max(abs(Q_in_trap), 1e-30),
        "Q_in_simp": Q_in_simp, "Q_out_simp": Q_out_simp,
        "delta_Q_simp": abs(Q_in_simp - Q_out_simp) / max(abs(Q_in_simp), 1e-30),
        "max_grad": float(np.nanmax(grad_mag)), "max_q": float(np.nanmax(q_mag)),
        "max_grad_x": float(mesh["x"][pos[1]]), "max_grad_y": float(mesh["y"][pos[0]]),
    }


# %% 网格外推与非线性求根
def richardson(f1, f2, f3):
    """按网格步长逐次减半的顺序输入三个结果，返回观测阶与外推值。"""
    d1, d2 = f1 - f2, f2 - f3
    if abs(d2) < 1e-15 or d1 * d2 <= 0:
        return float("nan"), f3
    p = float(np.log2(abs(d1 / d2)))
    return p, float(f3 + (f3 - f2) / (2.0**p - 1.0))


def bisection(f, lo, hi, tol_x=1e-6, tol_f=1e-7, max_iter=80):
    """用二分法求根，记录各步的中点与函数值。"""
    flo, fhi = f(lo), f(hi)
    if abs(flo) < tol_f:
        return lo, flo, 0, []
    if abs(fhi) < tol_f:
        return hi, fhi, 0, []
    if flo * fhi > 0:
        raise ValueError("二分法初始区间端点同号")
    hist = []
    for it in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        fmid = f(mid)
        hist.append((it, mid, fmid))
        if abs(fmid) < tol_f or 0.5 * (hi - lo) < tol_x:
            return mid, fmid, it, hist
        if flo * fmid < 0:
            hi = mid
        else:
            lo, flo = mid, fmid
    raise RuntimeError("二分法未收敛")


def secant(f, x0, x1, tol_x=1e-7, tol_f=1e-8, max_iter=50):
    """用割线法求根，历史记录包含两个初始点。"""
    f0, f1 = f(x0), f(x1)
    hist = [(0, x0, f0), (1, x1, f1)]
    if abs(f0) < tol_f:
        return x0, f0, 0, hist[:1]
    if abs(f1) < tol_f:
        return x1, f1, 0, hist
    for it in range(2, max_iter + 2):
        if abs(f1 - f0) < 1e-15:
            raise ValueError("割线法分母过小")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        f2 = f(x2)
        hist.append((it, x2, f2))
        if abs(f2) < tol_f:
            return x2, f2, it - 1, hist
        if abs(x2 - x1) < tol_x:
            break
        x0, f0, x1, f1 = x1, f1, x2, f2
    raise RuntimeError("割线法未达到残差要求")


# %% 烟囱算例的完整求解流程
def eval_chimney(k1=1.40, delta2=0.0, k2=0.25, h=0.01, tol=1e-11):
    """单次完整烟囱二维求解与工程指标计算。"""
    mesh = build_chimney_mesh(a=0.40, delta1=0.20, delta2=delta2, h=h)
    A, b = assemble_chimney(mesh, k1=k1, k2=k2)
    T_vec, it, _, res, _ = solve_cg(A, b, tol=tol, max_iter=10000)
    m = postprocess(mesh, T_vec, k1=k1, k2=k2)
    m["N"], m["cg_iters"], m["rel_res"] = mesh["N"], it, res
    return mesh, T_vec, m


# %% 数据导出
def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
