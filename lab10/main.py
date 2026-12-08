import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score, silhouette_score


# алгоритм нечіткої кластеризації Fuzzy C-Means (Бездек)
def fuzzy_c_means(X, c=3, m=2.0, eps=1e-5, max_iter=100, seed=42):
    n_samples = X.shape[0]
    rng = np.random.default_rng(seed)

    # початкова випадкова матриця належностей (сума по стовпцях = 1)
    U = rng.random((c, n_samples))
    U = U / np.sum(U, axis=0, keepdims=True)

    power = 2.0 / (m - 1.0)
    history = []
    last_delta = 0.0

    for _ in range(1, max_iter + 1):
        Um = U ** m
        # оновлюємо центри кластерів
        V = (Um @ X) / np.sum(Um, axis=1, keepdims=True)

        # евклідові відстані від точок до центрів
        diff = X[None, :, :] - V[:, None, :]
        dist_sq = np.sum(diff ** 2, axis=2)
        dist = np.sqrt(dist_sq)

        # оновлюємо матрицю належностей з безпечною обробкою збігу з центром
        U_new = np.zeros_like(U)
        for k in range(n_samples):
            col = dist[:, k]
            zero_mask = col < 1e-12
            if np.any(zero_mask):
                U_new[zero_mask, k] = 1.0 / np.sum(zero_mask)
            else:
                rel = col / np.min(col)
                weights = rel ** (-power)
                U_new[:, k] = weights / np.sum(weights)

        # значення цільової функції J_m на поточній ітерації
        history.append(float(np.sum((U_new ** m) * dist_sq)))

        last_delta = float(np.max(np.abs(U_new - U)))
        U = U_new
        if last_delta < eps:
            break

    # фінальні центри для узгодженості з кінцевою матрицею U
    Um = U ** m
    V = (Um @ X) / np.sum(Um, axis=1, keepdims=True)
    diff = X[None, :, :] - V[:, None, :]
    history[-1] = float(np.sum(Um * np.sum(diff ** 2, axis=2)))

    # впорядковуємо кластери за першою координатою центра
    order = np.argsort(V[:, 0])
    return U[order], V[order], history, len(history), last_delta


# розрахунок індексів якості нечіткої кластеризації
def evaluate_fcm(X, U, V, m, y_true=None):
    c, n_samples = U.shape
    diff = X[None, :, :] - V[:, None, :]
    dist_sq = np.sum(diff ** 2, axis=2)
    j_m = float(np.sum((U ** m) * dist_sq))

    # коефіцієнт розбиття PC та ентропія розбиття PE
    pc = float(np.sum(U ** 2) / n_samples)
    pe = float(-np.sum(U * np.log(np.clip(U, 1e-12, 1.0))) / n_samples)

    # індекс Ксі-Бені (менше значення = компактніші й розділені кластери)
    min_d2 = min(
        float(np.sum((V[i] - V[j]) ** 2))
        for i in range(c) for j in range(i + 1, c)
    )
    xb = float(j_m / (n_samples * max(min_d2, 1e-12)))

    # чіткі мітки за максимумом належності
    labels = np.argmax(U, axis=0)
    max_u = np.max(U, axis=0)
    sil = float(silhouette_score(X, labels)) if len(np.unique(labels)) > 1 else 0.0
    ari = float(adjusted_rand_score(y_true, labels)) if y_true is not None else None

    return {
        "J_m": j_m, "PC": pc, "PE": pe, "XB": xb, "Sil": sil, "ARI": ari,
        "mean_max_u": float(np.mean(max_u)),
        "uncertain": int(np.sum(max_u < 0.7)),
        "labels": labels, "max_u": max_u,
    }


# допоміжна функція для побудови діаграми розсіювання кластерів
def plot_clusters(ax, X_2d, V_2d, met, c_val, palette, xlabel, ylabel, title):
    labels, max_u = met["labels"], met["max_u"]
    for cl in range(c_val):
        mask = labels == cl
        alphas = np.clip(0.35 + 0.65 * max_u[mask], 0.35, 1.0)
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1], c=palette[cl], alpha=alphas,
            s=40, edgecolors="white", linewidths=0.4, label=f"C{cl + 1}",
        )
    unc = max_u < 0.7
    if np.any(unc):
        ax.scatter(
            X_2d[unc, 0], X_2d[unc, 1], facecolors="none", edgecolors="#111827",
            s=82, linewidths=1.1, linestyle="--", label="max u < 0.7",
        )
    ax.scatter(
        V_2d[:, 0], V_2d[:, 1], c="#111827", marker="X", s=145,
        edgecolors="white", linewidths=0.9, zorder=5, label="Центри",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="best", ncol=2, framealpha=0.9)


def main():
    # завантажуємо датасет Iris (150 об'єктів, 4 числові ознаки)
    iris = load_iris()
    X_all, y_true = iris.data, iris.target
    feat_names = [
        "Sepal length (см)", "Sepal width (см)",
        "Petal length (см)", "Petal width (см)",
    ]

    # базові параметри як у MATLAB findcluster за замовчуванням
    c_def, m_def, eps_def, max_it_def = 3, 2.0, 1e-5, 100

    # крок 1-3: вибір пар ознак (X-axis, Y-axis) та повний 4D простір
    configs = [
        ("Petal (L, W)", [2, 3]),
        ("Sepal (L, W)", [0, 1]),
        ("Усі 4 (4D)", [0, 1, 2, 3]),
    ]
    proj_results = {}
    print("=== Базова кластеризація FCM (c=3, m=2.0, eps=1e-5) ===")
    for name, cols in configs:
        X_sub = X_all[:, cols]
        U, V, hist, iters, _ = fuzzy_c_means(
            X_sub, c=c_def, m=m_def, eps=eps_def, max_iter=max_it_def
        )
        met = evaluate_fcm(X_sub, U, V, m_def, y_true=y_true)
        proj_results[name] = (U, V, hist, iters, met)
        print(
            f"{name:12s} | it={iters:2d} | Jm={met['J_m']:5.2f} | "
            f"PC={met['PC']:.4f} | PE={met['PE']:.4f} | XB={met['XB']:.4f} | "
            f"Sil={met['Sil']:.3f} | ARI={met['ARI']:.3f} | <0.7:{met['uncertain']:2d}"
        )

    U_4d, V_4d, _, _, met_4d = proj_results["Усі 4 (4D)"]
    print("\nЦентри кластерів у 4D просторі (c=3, m=2.0):")
    for i in range(c_def):
        coords = ", ".join(f"{val:.3f}" for val in V_4d[i])
        cnt = int(np.sum(met_4d["labels"] == i))
        print(f"  C{i + 1} (n={cnt:2d}): [{coords}]")

    # крок 4а: дослідження впливу кількості кластерів c
    c_values = [2, 3, 4, 5]
    c_study = []
    print("\n=== Вплив кількості кластерів c (4D, m=2.0, eps=1e-5) ===")
    for c_val in c_values:
        U_c, V_c, _, it_c, _ = fuzzy_c_means(
            X_all, c=c_val, m=m_def, eps=eps_def, max_iter=max_it_def
        )
        met_c = evaluate_fcm(X_all, U_c, V_c, m_def, y_true=y_true)
        c_study.append((c_val, U_c, V_c, it_c, met_c))
        print(
            f"c={c_val} | it={it_c:2d} | Jm={met_c['J_m']:6.2f} | "
            f"PC={met_c['PC']:.4f} | PE={met_c['PE']:.4f} | "
            f"XB={met_c['XB']:.4f} | Sil={met_c['Sil']:.4f} | ARI={met_c['ARI']:.4f}"
        )

    # крок 4б: дослідження впливу параметра нечіткості m
    m_values = [1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    m_study = {}
    print("\n=== Вплив параметра нечіткості m (4D, c=3, eps=1e-5) ===")
    for m_val in m_values:
        U_m, V_m, _, it_m, _ = fuzzy_c_means(
            X_all, c=c_def, m=m_val, eps=eps_def, max_iter=max_it_def
        )
        met_m = evaluate_fcm(X_all, U_m, V_m, m_val, y_true=y_true)
        m_study[m_val] = (U_m, V_m, it_m, met_m)
        print(
            f"m={m_val:.1f} | it={it_m:2d} | Jm={met_m['J_m']:5.2f} | "
            f"PC={met_m['PC']:.4f} | PE={met_m['PE']:.4f} | Sil={met_m['Sil']:.4f} | "
            f"mean_u={met_m['mean_max_u']:.4f} | <0.7:{met_m['uncertain']:3d}"
        )

    # вибираємо 3 ядерні та 2 межові об'єкти для аналізу векторів належності
    core_idx = [int(np.argmax(U_4d[i])) for i in range(c_def)]
    sorted_unc = np.argsort(met_4d["max_u"])
    boundary_idx = [int(sorted_unc[0]), int(sorted_unc[1])]
    sample_idx = core_idx + boundary_idx
    sample_tags = [
        f"#{core_idx[0]} (ядро C1)", f"#{core_idx[1]} (ядро C2)",
        f"#{core_idx[2]} (ядро C3)", f"#{boundary_idx[0]} (межа 1)",
        f"#{boundary_idx[1]} (межа 2)",
    ]

    print("\nВектори належності u_ik для характерних об'єктів:")
    for m_show in [1.2, 2.0, 3.5]:
        U_m = m_study[m_show][0]
        print(f"  m = {m_show:.1f}:")
        for idx, tag in zip(sample_idx, sample_tags):
            u_vec = U_m[:, idx]
            print(
                f"    {tag:15s} -> [{u_vec[0]:.3f}, {u_vec[1]:.3f}, {u_vec[2]:.3f}] "
                f"(max={np.max(u_vec):.3f})"
            )

    # крок 4в: дослідження впливу порогу зупинки eps
    eps_values = [1e-2, 1e-3, 1e-5, 1e-7]
    print("\n=== Вплив точності зупинки eps (4D, c=3, m=2.0) ===")
    for eps_val in eps_values:
        U_e, V_e, _, it_e, delta_e = fuzzy_c_means(
            X_all, c=c_def, m=m_def, eps=eps_val, max_iter=max_it_def
        )
        met_e = evaluate_fcm(X_all, U_e, V_e, m_def, y_true=y_true)
        print(
            f"eps={eps_val:.0e} | it={it_e:2d} | Jm={met_e['J_m']:.6f} | "
            f"PC={met_e['PC']:.5f} | XB={met_e['XB']:.5f} | max|dU|={delta_e:.2e}"
        )

    palette = ["#2563EB", "#EA580C", "#16A34A", "#9333EA", "#DC2626"]

    # графік 1: дві пари ознак (X-axis, Y-axis) та крива збіжності J_m
    fig1 = plt.figure(figsize=(10.5, 7.6))
    gs1 = GridSpec(2, 2, figure=fig1, height_ratios=[1.2, 0.95], hspace=0.40, wspace=0.25)

    for key, label, cols, slot in [
        ("Petal (L, W)", "Petal length vs Petal width", [2, 3], gs1[0, 0]),
        ("Sepal (L, W)", "Sepal length vs Sepal width", [0, 1], gs1[0, 1]),
    ]:
        _, V_p, _, _, met_p = proj_results[key]
        t_str = (
            f"{label}\n"
            f"(PC={met_p['PC']:.3f}, XB={met_p['XB']:.3f}, Sil={met_p['Sil']:.3f})"
        )
        plot_clusters(
            fig1.add_subplot(slot), X_all[:, cols], V_p, met_p, c_def,
            palette, feat_names[cols[0]], feat_names[cols[1]], t_str,
        )

    ax_conv = fig1.add_subplot(gs1[1, :])
    for name, col, style in [
        ("Усі 4 (4D)", "#2563EB", "-o"),
        ("Petal (L, W)", "#16A34A", "-s"),
        ("Sepal (L, W)", "#EA580C", "-^"),
    ]:
        hist = proj_results[name][2]
        ax_conv.plot(
            range(1, len(hist) + 1), hist, style, color=col, markersize=4,
            linewidth=1.7, label=f"{name} (it={len(hist)}, J_m={hist[-1]:.2f})",
        )
    ax_conv.set_xlabel("Номер ітерації t")
    ax_conv.set_ylabel("Цільова функція J_m")
    ax_conv.set_title("Збіжність цільової функції J_m (c=3, m=2.0)", fontsize=10.5)
    ax_conv.grid(True, linestyle="--", alpha=0.4)
    ax_conv.legend(fontsize=8.5, loc="upper right")
    fig1.suptitle(
        "Нечітка кластеризація FCM: вибір пар ознак та збіжність",
        fontsize=12, fontweight="bold",
    )
    fig1.subplots_adjust(top=0.90, bottom=0.08, left=0.08, right=0.97)

    # графік 2: розбиття для c = 2, 3, 4, 5 у проєкції Petal
    fig2, axes2 = plt.subplots(2, 2, figsize=(10.2, 7.2))
    for ax, (c_val, _, V_c, _, met_c) in zip(axes2.ravel(), c_study):
        c_title = (
            f"c = {c_val} "
            f"(J_m={met_c['J_m']:.1f}, XB={met_c['XB']:.3f}, Sil={met_c['Sil']:.3f})"
        )
        plot_clusters(
            ax, X_all[:, [2, 3]], V_c[:, [2, 3]], met_c, c_val,
            palette, feat_names[2], feat_names[3], c_title,
        )
    fig2.suptitle(
        "Вплив кількості кластерів c (4D FCM, проєкція Petal)",
        fontsize=12, fontweight="bold",
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.95])

    # графік 3: індекси валідності залежно від кількості кластерів c
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    j_vals = [x[4]["J_m"] for x in c_study]
    xb_vals = [x[4]["XB"] for x in c_study]
    pc_vals = [x[4]["PC"] for x in c_study]
    sil_vals = [x[4]["Sil"] for x in c_study]
    ari_vals = [x[4]["ARI"] for x in c_study]

    ax3a.plot(c_values, j_vals, "-o", color="#2563EB", lw=2.0, label="J_m (ліва вісь)")
    ax3a.set_xlabel("Кількість кластерів c")
    ax3a.set_ylabel("Цільова функція J_m", color="#2563EB")
    ax3a.tick_params(axis="y", labelcolor="#2563EB")
    ax3a.set_xticks(c_values)
    ax3a.grid(True, linestyle="--", alpha=0.4)

    ax3a_r = ax3a.twinx()
    ax3a_r.plot(
        c_values, xb_vals, "--s", color="#DC2626", lw=2.0, label="Xie-Beni XB"
    )
    ax3a_r.set_ylabel("Індекс Xie-Beni (XB)", color="#DC2626")
    ax3a_r.tick_params(axis="y", labelcolor="#DC2626")
    ax3a_r.set_ylim(0.0, 0.75)
    ax3a.set_title("Цільова функція J_m та індекс Xie-Beni", fontsize=10.5)
    l1, lb1 = ax3a.get_legend_handles_labels()
    l2, lb2 = ax3a_r.get_legend_handles_labels()
    ax3a.legend(l1 + l2, lb1 + lb2, loc="upper center", fontsize=8.2)

    ax3b.plot(c_values, pc_vals, "-o", color="#16A34A", lw=2.0, label="PC")
    ax3b.plot(c_values, sil_vals, "-s", color="#EA580C", lw=2.0, label="Silhouette")
    ax3b.plot(
        c_values, ari_vals, "-^", color="#9333EA", lw=2.0, label="ARI (еталон)"
    )
    ax3b.set_xlabel("Кількість кластерів c")
    ax3b.set_ylabel("Значення метрики")
    ax3b.set_xticks(c_values)
    ax3b.set_ylim(0.32, 0.96)
    ax3b.set_title("Метрики якості PC, Silhouette та ARI", fontsize=10.5)
    ax3b.grid(True, linestyle="--", alpha=0.4)
    ax3b.legend(fontsize=8.5, loc="best")
    fig3.suptitle(
        "Індекси валідності залежно від числа кластерів c",
        fontsize=11.5, fontweight="bold",
    )
    fig3.tight_layout(rect=[0, 0, 1, 0.93])

    # графік 4: вплив експоненти нечіткості m на PC, PE та належності точок
    fig4 = plt.figure(figsize=(10.6, 7.2))
    gs4 = GridSpec(2, 3, figure=fig4, height_ratios=[1.0, 1.05], hspace=0.44, wspace=0.25)

    ax4_top = fig4.add_subplot(gs4[0, :])
    pc_m = [m_study[mv][3]["PC"] for mv in m_values]
    pe_m = [m_study[mv][3]["PE"] for mv in m_values]
    mean_u_m = [m_study[mv][3]["mean_max_u"] for mv in m_values]

    ax4_top.plot(m_values, pc_m, "-o", color="#2563EB", lw=2.0, label="Коефіцієнт PC")
    ax4_top.plot(m_values, pe_m, "-s", color="#DC2626", lw=2.0, label="Ентропія PE")
    ax4_top.plot(
        m_values, mean_u_m, "-^", color="#16A34A", lw=2.0, label="Середня max(u_ik)"
    )
    ax4_top.axhline(1.0 / c_def, color="#2563EB", ls=":", alpha=0.6, label="PC = 1/3")
    ax4_top.axhline(np.log(c_def), color="#DC2626", ls=":", alpha=0.6, label="PE = ln(3)")
    ax4_top.set_xlabel("Параметр нечіткості m")
    ax4_top.set_ylabel("Значення показника")
    ax4_top.set_ylim(0.0, 1.32)
    ax4_top.set_title(
        "Залежність PC, PE та впевненості належності від m (c=3)", fontsize=10.5
    )
    ax4_top.grid(True, linestyle="--", alpha=0.4)
    ax4_top.legend(fontsize=8.2, ncol=3, loc="upper center", framealpha=0.92)

    short_labels = [
        f"#{core_idx[0]}\n(C1)", f"#{core_idx[1]}\n(C2)",
        f"#{core_idx[2]}\n(C3)", f"#{boundary_idx[0]}\n(межа)",
        f"#{boundary_idx[1]}\n(межа)",
    ]
    x_pos = np.arange(len(sample_idx))
    for col_i, m_show in enumerate([1.2, 2.0, 3.5]):
        ax_b = fig4.add_subplot(gs4[1, col_i])
        U_m = m_study[m_show][0][:, sample_idx]
        bottom = np.zeros(len(sample_idx))
        for cl in range(c_def):
            ax_b.bar(
                x_pos, U_m[cl], bottom=bottom, width=0.58,
                color=palette[cl], alpha=0.88, edgecolor="white", label=f"C{cl + 1}",
            )
            bottom += U_m[cl]
        ax_b.set_xticks(x_pos)
        ax_b.set_xticklabels(short_labels, fontsize=7.8)
        ax_b.set_ylim(0, 1.05)
        ax_b.set_title(f"Належності u_ik при m = {m_show:.1f}", fontsize=10)
        if col_i == 0:
            ax_b.set_ylabel("Ступінь належності u_ik")
            ax_b.legend(fontsize=8, loc="lower right", framealpha=0.9)
        ax_b.grid(axis="y", linestyle="--", alpha=0.4)

    fig4.suptitle(
        "Вплив параметра нечіткості m на розмитість меж кластерів",
        fontsize=12, fontweight="bold",
    )
    fig4.subplots_adjust(top=0.90, bottom=0.10, left=0.07, right=0.98)

    plt.show()


if __name__ == "__main__":
    main()
