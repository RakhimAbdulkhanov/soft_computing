import numpy as np
import matplotlib.pyplot as plt


# максимінна композиція нечітких бінарних відношень S o Q
def max_min_composition(S, Q):
    n_x, n_y = S.shape
    n_z = Q.shape[1]
    res = np.zeros((n_x, n_z), dtype=float)
    for i in range(n_x):
        for k in range(n_z):
            res[i, k] = np.max(np.minimum(S[i, :], Q[:, k]))
    return res


# альтернативна максимультиплікативна (max-prod) композиція S * Q
def max_prod_composition(S, Q):
    n_x, n_y = S.shape
    n_z = Q.shape[1]
    res = np.zeros((n_x, n_z), dtype=float)
    for i in range(n_x):
        for k in range(n_z):
            res[i, k] = np.max(S[i, :] * Q[:, k])
    return res


def print_matrix(title, mat, row_labels, col_labels):
    print(f"\n{title}:")
    header = f"{'':14s}" + "".join(f"{c:>11s}" for c in col_labels)
    print(header)
    for r_lbl, row in zip(row_labels, mat):
        vals = "".join(f"{v:11.2f}" for v in row)
        print(f"{r_lbl:14s}{vals}")


def main():
    # множина спеціальностей X (4), характеристик Y (7), претендентів Z (6)
    professions = ["Менеджер", "Програміст", "Водій", "Секретар"]
    traits = [
        "Гнучкість мислення",
        "Швидкі рішення",
        "Концентрація уваги",
        "Зорова пам'ять",
        "Витривалість",
        "Швидкість реакції",
        "Відповідальність",
    ]
    candidates = ["Андрієнко", "Василенко", "Іваненко", "Дмитренко", "Петренко", "Романенко"]

    # матриця профілювання спеціальностей M_S (4x7)
    M_S = np.array([
        [0.7, 0.9, 0.5, 0.3, 0.4, 0.2, 0.8],  # менеджер
        [0.9, 0.6, 0.9, 0.6, 0.5, 0.2, 0.6],  # програміст
        [0.3, 0.7, 0.7, 0.6, 0.9, 0.9, 0.6],  # водій
        [0.4, 0.5, 0.6, 0.9, 0.5, 0.3, 0.9],  # секретар
    ])

    # матриця профілювання претендентів M_Q (7x6)
    M_Q = np.array([
        [0.4, 0.9, 0.8, 0.5, 0.6, 0.3],  # y1 гнучкість мислення
        [0.8, 0.6, 0.9, 0.4, 0.7, 0.5],  # y2 швидкі рішення
        [0.8, 0.9, 0.5, 0.7, 0.6, 0.4],  # y3 концентрація уваги
        [0.7, 0.6, 0.4, 0.9, 0.5, 0.5],  # y4 зорова пам'ять
        [0.9, 0.5, 0.6, 0.5, 0.7, 0.8],  # y5 витривалість
        [0.9, 0.3, 0.4, 0.3, 0.6, 0.7],  # y6 швидкість реакції
        [0.6, 0.7, 0.8, 0.9, 0.5, 0.4],  # y7 відповідальність
    ])

    # обчислюєм дві композиції
    R_maxmin = max_min_composition(M_S, M_Q)
    R_maxprod = max_prod_composition(M_S, M_Q)

    print_matrix("Матриця композиції S o Q (max-min)", R_maxmin, professions, candidates)
    print_matrix("Матриця альтернативної композиції S * Q (max-prod)", R_maxprod, professions, candidates)

    # аналіз переваг (найвища оцінка) і недоліків (найнижча оцінка) для кожного претендента
    print("\nРекомендації для претендентів (переваги та недоліки):")
    for k, cand in enumerate(candidates):
        col_mm = R_maxmin[:, k]
        col_mp = R_maxprod[:, k]
        best_mm = [professions[i] for i in range(len(professions)) if np.isclose(col_mm[i], np.max(col_mm))]
        worst_mm = [professions[i] for i in range(len(professions)) if np.isclose(col_mm[i], np.min(col_mm))]
        best_mp = [professions[i] for i in range(len(professions)) if np.isclose(col_mp[i], np.max(col_mp))]
        worst_mp = [professions[i] for i in range(len(professions)) if np.isclose(col_mp[i], np.min(col_mp))]
        print(
            f"  {cand:10s} | max-min: + {', '.join(best_mm)} ({np.max(col_mm):.2f}), "
            f"- {', '.join(worst_mm)} ({np.min(col_mm):.2f}) | "
            f"max-prod: + {', '.join(best_mp)} ({np.max(col_mp):.2f}), "
            f"- {', '.join(worst_mp)} ({np.min(col_mp):.2f})"
        )

    # найкращий претендент на кожну спеціальність
    print("\nНайкращі претенденти за спеціальностями:")
    for i, prof in enumerate(professions):
        best_c_mm = [candidates[k] for k in range(len(candidates)) if np.isclose(R_maxmin[i, k], np.max(R_maxmin[i, :]))]
        best_c_mp = [candidates[k] for k in range(len(candidates)) if np.isclose(R_maxprod[i, k], np.max(R_maxprod[i, :]))]
        print(
            f"  {prof:11s} | max-min: {', '.join(best_c_mm)} ({np.max(R_maxmin[i, :]):.2f}) | "
            f"max-prod: {', '.join(best_c_mp)} ({np.max(R_maxprod[i, :]):.2f})"
        )

    # порівняння розбіжності між методами
    diff = R_maxmin - R_maxprod
    print(f"\nСередня різниця (max-min - max-prod): {np.mean(diff):.3f}, максимальна: {np.max(diff):.3f}")

    # візуалізація теплових карт обох композицій
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, mat, title in [
        (axes[0], R_maxmin, "Максимінна композиція (max-min)"),
        (axes[1], R_maxprod, "Максимультиплікативна композиція (max-prod)"),
    ]:
        im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(candidates)))
        ax.set_xticklabels(candidates, rotation=25, ha="right")
        ax.set_yticks(range(len(professions)))
        ax.set_yticklabels(professions)
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                color = "white" if mat[i, j] > 0.65 else "black"
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Порівняння результатів композиції нечітких відношень S та Q", fontsize=12)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
