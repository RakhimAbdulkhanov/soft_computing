import itertools
import numpy as np
import matplotlib.pyplot as plt


# ребра графа з таблиці: (u, v, довжина l, початковий феромон tau0)
EDGES = [
    (1, 2, 22, 3), (1, 3, 77, 2), (1, 4, 81, 3), (1, 5, 51, 2), (2, 3, 32, 2),
    (2, 4, 30, 2), (2, 5, 87, 3), (3, 4, 34, 1), (3, 5, 24, 1), (4, 5, 13, 2),
]

# параметри варіанту 1 та моделювання
VARIANT_P, VARIANT_Q, VARIANT_D = 0.78, 0.22, 45.0
RHO = 0.5
N_ANTS, N_ITERS, N_RUNS = 5, 50, 100


# симетричні матриці відстаней та початкових феромонів
def build_matrices(edges, n=5):
    dist = np.zeros((n, n), dtype=float)
    tau0 = np.zeros((n, n), dtype=float)
    for u, v, length, tau in edges:
        dist[u - 1, v - 1] = dist[v - 1, u - 1] = length
        tau0[u - 1, v - 1] = tau0[v - 1, u - 1] = tau
    return dist, tau0


# точний перебір усіх 12 унікальних неорієнтованих циклів із вершини 1
def brute_force_tsp(dist):
    n = dist.shape[0]
    tours, seen = [], set()
    for perm in itertools.permutations(range(1, n)):
        if perm[::-1] in seen:
            continue
        seen.add(perm)
        path = [0] + list(perm) + [0]
        length = sum(dist[path[i], path[i + 1]] for i in range(n))
        tours.append((float(length), path))
    tours.sort(key=lambda item: item[0])
    return tours


def format_path(path):
    return "-".join(str(node + 1) for node in path)


# мурашиний алгоритм для задачі комівояжера зі стартом у мурашнику (вершина 1)
def run_aco(dist, tau0, p, q, d=VARIANT_D, rho=RHO,
            n_ants=N_ANTS, n_iters=N_ITERS, opt_len=None, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)

    n = dist.shape[0]
    dist_list = dist.tolist()
    tau = tau0.astype(float).tolist()

    # видимість ребер eta = 1 / l у степені q
    eta_q = [
        [(1.0 / dist_list[i][j]) ** q if i != j else 0.0 for j in range(n)]
        for i in range(n)
    ]

    best_len, best_path, first_opt_iter = float("inf"), None, None
    iter1_routes, iter_best, iter_mean, best_hist = [], [], [], []
    last_lens = []

    for it in range(1, n_iters + 1):
        # матриця привабливості переходів tau^p * eta^q
        des = [
            [(tau[i][j] ** p) * eta_q[i][j] if i != j else 0.0 for j in range(n)]
            for i in range(n)
        ]

        it_paths, it_lens = [], []
        for _ in range(n_ants):
            cur = 0
            visited = [True] + [False] * (n - 1)
            path, total = [0], 0.0

            for _step in range(n - 1):
                cands = [j for j in range(1, n) if not visited[j]]
                weights = [des[cur][j] for j in cands]
                r = rng.random() * sum(weights)
                acc, nxt = 0.0, cands[-1]
                for c, w in zip(cands, weights):
                    acc += w
                    if r <= acc:
                        nxt = c
                        break
                total += dist_list[cur][nxt]
                visited[nxt] = True
                path.append(nxt)
                cur = nxt

            total += dist_list[cur][0]
            path.append(0)
            it_paths.append(path)
            it_lens.append(total)

            if total < best_len:
                best_len, best_path = total, path
            if opt_len is not None and total == opt_len and first_opt_iter is None:
                first_opt_iter = it

        if it == 1:
            iter1_routes = list(zip(it_paths, it_lens))

        iter_best.append(min(it_lens))
        iter_mean.append(sum(it_lens) / n_ants)
        best_hist.append(best_len)
        last_lens = it_lens

        # випаровування та нанесення феромонів за маршрутами 5 агентів
        keep = 1.0 - rho
        for i in range(n):
            for j in range(n):
                tau[i][j] *= keep

        for path, length in zip(it_paths, it_lens):
            deposit = d / length
            for k in range(n):
                u, v = path[k], path[k + 1]
                tau[u][v] += deposit
                tau[v][u] += deposit

    return {
        "best_len": best_len,
        "best_path": best_path,
        "first_opt_iter": first_opt_iter,
        "iter1_routes": iter1_routes,
        "iter_best_hist": iter_best,
        "iter_mean_hist": iter_mean,
        "best_so_far_hist": best_hist,
        "final_mean": sum(last_lens) / n_ants,
        "final_tau": np.array(tau, dtype=float),
    }


# монте-карло оцінка впливу параметрів p та q (p + q = 1)
def sweep_parameters(dist, tau0, p_values, opt_len,
                     n_runs=N_RUNS, n_iters=N_ITERS, seed=2026):
    results = []
    for p in p_values:
        q = round(1.0 - p, 2)
        rng = np.random.default_rng(seed)
        best_lens, first_iters, final_means = [], [], []

        for _ in range(n_runs):
            res = run_aco(
                dist, tau0, p=p, q=q, d=VARIANT_D, rho=RHO,
                n_ants=N_ANTS, n_iters=n_iters, opt_len=opt_len, rng=rng,
            )
            best_lens.append(res["best_len"])
            if res["first_opt_iter"] is not None:
                first_iters.append(res["first_opt_iter"])
            final_means.append(res["final_mean"])

        results.append({
            "p": p,
            "q": q,
            "hit50_pct": sum(x == opt_len for x in best_lens) / n_runs * 100.0,
            "hit5_pct": sum(x <= 5 for x in first_iters) / n_runs * 100.0,
            "mean_best": float(np.mean(best_lens)),
            "mean_first_iter": float(np.mean(first_iters)) if first_iters else np.nan,
            "mean_final_len": float(np.mean(final_means)),
        })
    return results


# граф маршрутів K5 із виділеним оптимальним циклом
def plot_graph(edges, best_path, best_len):
    angles_deg = {4: 90.0, 3: 18.0, 2: -54.0, 1: -126.0, 5: 162.0}
    coords = {
        k: (np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a)))
        for k, a in angles_deg.items()
    }
    opt_edges = {
        (min(best_path[i] + 1, best_path[i + 1] + 1),
         max(best_path[i] + 1, best_path[i + 1] + 1))
        for i in range(len(best_path) - 1)
    }

    # позиції підписів ребер щоб не перекривались на діагоналях
    label_pos = {
        (1, 2): (0.50, (0.00, -0.14)), (2, 3): (0.50, (0.17, -0.04)),
        (3, 4): (0.50, (0.14, 0.11)),  (4, 5): (0.50, (-0.14, 0.11)),
        (1, 5): (0.50, (-0.17, -0.04)), (1, 3): (0.72, (0.03, -0.11)),
        (1, 4): (0.74, (-0.14, 0.02)), (2, 4): (0.74, (0.14, 0.02)),
        (2, 5): (0.72, (-0.03, -0.11)), (3, 5): (0.50, (0.00, 0.09)),
    }

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    for u, v, length, tau in edges:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        key = (min(u, v), max(u, v))
        is_opt = key in opt_edges
        ax.plot(
            [x1, x2], [y1, y2],
            color="#D94E28" if is_opt else "#94A3B8",
            linewidth=3.2 if is_opt else 1.4,
            linestyle="-" if is_opt else "--",
            zorder=3 if is_opt else 1,
        )
        t_frac, (dx, dy) = label_pos[key]
        ax.text(
            x1 + t_frac * (x2 - x1) + dx, y1 + t_frac * (y2 - y1) + dy,
            f"l={length}, τ0={tau}", fontsize=8.8,
            fontweight="bold" if is_opt else "normal",
            color="#9A2E14" if is_opt else "#334155", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#E2E8F0", alpha=0.92),
            zorder=4,
        )

    for node, (x, y) in coords.items():
        ax.scatter(
            [x], [y], s=720, color="#D94E28" if node == 1 else "#1E40AF",
            edgecolors="white", linewidths=2.2, zorder=5,
        )
        ax.text(x, y, str(node), color="white", fontsize=12, fontweight="bold",
                ha="center", va="center", zorder=6)

    hx, hy = coords[1]
    ax.text(hx - 0.14, hy - 0.18, "Мурашник (старт)", fontsize=10,
            fontweight="bold", color="#9A2E14", ha="center")
    lbl_opt = f"Оптимальний цикл {format_path(best_path)} (L = {best_len:.0f})"
    ax.plot([], [], color="#D94E28", linewidth=3.2, label=lbl_opt)
    ax.plot([], [], color="#94A3B8", linewidth=1.4, linestyle="--",
            label="Інші ребра графа K5")
    ax.legend(loc="lower center", ncol=2, frameon=True, fontsize=8.8)
    ax.set_title("Схема маршрутів K5 та знайдений оптимальний цикл (Варіант 1)",
                 fontsize=11.2, fontweight="bold")
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.32, 1.24)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()
    return fig


# збіжність алгоритму та перерозподіл феромонів для варіанту 1
def plot_convergence_and_pheromones(edges, var_res, opt_len):
    iters = np.arange(1, len(var_res["best_so_far_hist"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))

    ax1 = axes[0]
    ax1.plot(iters, var_res["iter_mean_hist"], color="#64748B", alpha=0.75,
             linewidth=1.6, label="Середня довжина 5 агентів")
    ax1.plot(iters, var_res["iter_best_hist"], color="#2563EB", alpha=0.85,
             linewidth=1.5, linestyle="--", label="Найкраща на ітерації")
    ax1.plot(iters, var_res["best_so_far_hist"], color="#D94E28",
             linewidth=2.5, label="Глобально найкраща")
    ax1.axhline(opt_len, color="#15803D", linestyle=":", linewidth=1.6,
                label=f"Точний оптимум (L = {opt_len:.0f})")
    if var_res["first_opt_iter"] is not None:
        fi = var_res["first_opt_iter"]
        ax1.scatter([fi], [opt_len], color="#15803D", s=55, zorder=5)
        ax1.annotate(
            f"Ітерація {fi}", xy=(fi, opt_len), xytext=(fi + 6, opt_len + 18),
            arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.2),
            fontsize=9, fontweight="bold", color="#15803D",
        )
    ax1.set_xlabel("Ітерація")
    ax1.set_ylabel("Довжина маршруту L")
    ax1.set_ylim(144, 295)
    ax1.set_title(f"Збіжність ACO (p={VARIANT_P}, q={VARIANT_Q}, d={VARIANT_D:.0f})",
                  fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.3, loc="upper right")

    ax2 = axes[1]
    bp = var_res["best_path"]
    opt_edges = {
        (min(bp[i] + 1, bp[i + 1] + 1), max(bp[i] + 1, bp[i + 1] + 1))
        for i in range(len(bp) - 1)
    }
    edge_labels = [f"{u}-{v}" for u, v, _, _ in edges]
    tau_init = [tau for _, _, _, tau in edges]
    tau_opt = [
        var_res["final_tau"][u - 1, v - 1] if (min(u, v), max(u, v)) in opt_edges else 0.0
        for u, v, _, _ in edges
    ]
    tau_oth = [
        var_res["final_tau"][u - 1, v - 1] if (min(u, v), max(u, v)) not in opt_edges else 0.0
        for u, v, _, _ in edges
    ]

    x, w = np.arange(len(edges)), 0.36
    ax2.bar(x - w / 2, tau_init, w, color="#CBD5E1", edgecolor="#64748B",
            label="Початковий τ(0)")
    ax2.bar(x + w / 2, tau_opt, w, color="#D94E28", alpha=0.92,
            label="Фінальний τ(50) - оптим. ребра")
    ax2.bar(x + w / 2, tau_oth, w, color="#2563EB", alpha=0.88,
            label="Фінальний τ(50) - інші ребра")
    ax2.set_xticks(x)
    ax2.set_xticklabels(edge_labels, fontsize=9)
    ax2.set_xlabel("Ребро графа")
    ax2.set_ylabel("Інтенсивність феромону τ")
    ax2.set_ylim(0, 4.15)
    ax2.set_title("Еволюція феромонів за 50 ітерацій", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.2, loc="upper right")

    plt.tight_layout()
    return fig


# графіки чутливості оптимізації до параметрів p і q (p + q = 1)
def plot_sensitivity(sweep_res):
    p_vals = [r["p"] for r in sweep_res]
    hit50 = [r["hit50_pct"] for r in sweep_res]
    hit5 = [r["hit5_pct"] for r in sweep_res]
    mean_best = [r["mean_best"] for r in sweep_res]
    mean_first = [r["mean_first_iter"] for r in sweep_res]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))

    ax1 = axes[0]
    l1 = ax1.plot(p_vals, hit50, marker="o", color="#1D4ED8", linewidth=2.0,
                  label="Успішність за 50 ітерацій (%)")
    l2 = ax1.plot(p_vals, hit5, marker="s", color="#15803D", linewidth=2.0,
                  linestyle="--", label="Успішність за перші 5 ітерацій (%)")
    ax1.axvline(VARIANT_P, color="#D94E28", linestyle=":", linewidth=1.8)
    ax1.set_xlabel("Вага феромону p (де q = 1 - p)")
    ax1.set_ylabel("Частка запусків із оптимумом (%)")
    ax1.set_ylim(58, 105)
    ax1.set_title("Ймовірність знаходження оптимуму", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax1_r = ax1.twinx()
    l3 = ax1_r.plot(p_vals, mean_best, marker="^", color="#7C3AED", linewidth=1.6,
                    linestyle="-.", label="Середня найкраща довжина")
    ax1_r.set_ylabel("Середня найкраща довжина L", color="#7C3AED")
    ax1_r.tick_params(axis="y", labelcolor="#7C3AED")
    ax1_r.set_ylim(151.6, 153.3)

    v_line = plt.Line2D([0], [0], color="#D94E28", linestyle=":", linewidth=1.8)
    lines = l1 + l2 + l3 + [v_line]
    labels = [ln.get_label() for ln in (l1 + l2 + l3)] + [f"Варіант 1 (p={VARIANT_P})"]
    ax1.legend(lines, labels, fontsize=7.9, loc="lower left")

    ax2 = axes[1]
    ax2.plot(p_vals, mean_first, marker="o", color="#0F766E", linewidth=2.2,
             label="Середня ітерація першого оптимуму")
    ax2.axvline(VARIANT_P, color="#D94E28", linestyle=":", linewidth=1.8,
                label=f"Варіант 1 (p={VARIANT_P}, q={VARIANT_Q})")
    for pv, mv in zip(p_vals, mean_first):
        if pv in (0.0, 0.5, VARIANT_P, 1.0):
            dx = -16 if pv == VARIANT_P else 0
            ax2.annotate(
                f"{mv:.2f}", xy=(pv, mv), xytext=(dx, 9),
                textcoords="offset points", ha="center",
                fontsize=8.5, fontweight="bold", color="#0F766E",
            )
    ax2.set_xlabel("Вага феромону p (де q = 1 - p)")
    ax2.set_ylabel("Середній номер ітерації")
    ax2.set_ylim(1.2, 4.5)
    ax2.set_title("Швидкість досягнення глобального оптимуму",
                  fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    return fig


def main():
    dist, tau0 = build_matrices(EDGES)
    all_tours = brute_force_tsp(dist)
    opt_len, opt_path = all_tours[0]
    worst_len, worst_path = all_tours[-1]

    print(f"Унікальних циклів у K5: {len(all_tours)}")
    print(f"Точний оптимум (повний перебір): {format_path(opt_path)} | L = {opt_len:.0f}")
    print(f"Найгірший цикл: {format_path(worst_path)} | L = {worst_len:.0f}")
    print("Топ-4 найкоротших маршрутів:")
    for idx, (length, path) in enumerate(all_tours[:4], 1):
        print(f"  {idx}. {format_path(path)} -> L = {length:.0f}")

    # крок 1: запуск ACO для варіанту 1 (5 агентів, 50 ітерацій)
    var_res = run_aco(
        dist, tau0, p=VARIANT_P, q=VARIANT_Q, d=VARIANT_D, rho=RHO,
        n_ants=N_ANTS, n_iters=N_ITERS, opt_len=opt_len,
        rng=np.random.default_rng(42),
    )

    print(f"\nВаріант 1 (p={VARIANT_P}, q={VARIANT_Q}, d={VARIANT_D:.0f}, "
          f"rho={RHO}, m={N_ANTS}, iters={N_ITERS}):")
    print("Маршрути 5 агентів на ітерації 1:")
    for k, (path, length) in enumerate(var_res["iter1_routes"], 1):
        print(f"  Агент {k}: {format_path(path)} -> L = {length:.0f}")
    print(f"Середня довжина на ітерації 1: {var_res['iter_mean_hist'][0]:.1f}")
    print(f"Знайдений найкращий маршрут: {format_path(var_res['best_path'])} "
          f"| L = {var_res['best_len']:.0f}")
    print(f"Перша ітерація досягнення оптимуму: {var_res['first_opt_iter']}")
    print(f"Середня довжина на ітерації {N_ITERS}: {var_res['final_mean']:.1f}")

    # крок 2: дослідження впливу параметрів p і q (p + q = 1)
    p_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, VARIANT_P, 0.8, 0.9, 1.0]
    sweep_res = sweep_parameters(
        dist, tau0, p_grid, opt_len, n_runs=N_RUNS, n_iters=N_ITERS, seed=2026
    )

    print(f"\nВплив параметрів p та q ({N_RUNS} запусків x {N_ITERS} ітерацій):")
    print(f"{'p':>5s} {'q':>5s} | {'Успіх50%':>8s} {'Успіх5%':>8s} "
          f"{'Сер.найкр':>10s} {'Сер.ітер':>9s} {'Сер.фін':>8s}")
    for r in sweep_res:
        mark = " *" if abs(r["p"] - VARIANT_P) < 1e-9 else ""
        print(
            f"{r['p']:5.2f} {r['q']:5.2f} | {r['hit50_pct']:7.1f}% {r['hit5_pct']:7.1f}% "
            f"{r['mean_best']:10.2f} {r['mean_first_iter']:9.2f} "
            f"{r['mean_final_len']:8.2f}{mark}"
        )

    plot_graph(EDGES, var_res["best_path"], var_res["best_len"])
    plot_convergence_and_pheromones(EDGES, var_res, opt_len)
    plot_sensitivity(sweep_res)
    plt.show()


if __name__ == "__main__":
    main()
