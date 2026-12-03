import numpy as np
import matplotlib.pyplot as plt


# максимінна композиція S o Q
def max_min_composition(S, Q):
    rows = S.shape[0]
    cols = Q.shape[1]
    res = np.zeros((rows, cols))
    for i in range(rows):
        for k in range(cols):
            mins = np.minimum(S[i, :], Q[:, k])
            res[i, k] = np.max(mins)
    return np.round(res, 4)


# максимультиплікативна композиція S * Q
def max_prod_composition(S, Q):
    rows = S.shape[0]
    cols = Q.shape[1]
    res = np.zeros((rows, cols))
    for i in range(rows):
        for k in range(cols):
            prods = S[i, :] * Q[:, k]
            res[i, k] = np.max(prods)
    return np.round(res, 4)


def find_best_and_worst(values, names):
    max_val = np.max(values)
    min_val = np.min(values)
    best = []
    worst = []
    for i in range(len(names)):
        if values[i] == max_val:
            best.append(names[i])
        if values[i] == min_val:
            worst.append(names[i])
    return best, max_val, worst, min_val


def print_matrix(title, mat, row_names, col_names):
    print(f"\n{title}:")
    header = f"{'':14s}"
    for col in col_names:
        header += f"{col:>11s}"
    print(header)
    for i in range(len(row_names)):
        line = f"{row_names[i]:14s}"
        for j in range(len(col_names)):
            line += f"{mat[i, j]:11.2f}"
        print(line)


def main():
    professions = ["Менеджер", "Програміст", "Водій", "Секретар"]
    candidates = ["Андрієнко", "Василенко", "Іваненко", "Дмитренко", "Петренко", "Романенко"]

    # матриця профілювання спеціальностей M_S (4x7): рядки - спеціальності, стовпці - характеристики y1..y7
    M_S = np.array([
        [0.8, 0.9, 0.6, 0.3, 0.5, 0.2, 0.8],
        [0.9, 0.6, 0.9, 0.7, 0.5, 0.2, 0.7],
        [0.3, 0.8, 0.6, 0.5, 0.9, 0.9, 0.6],
        [0.4, 0.5, 0.7, 0.8, 0.5, 0.3, 0.9],
    ])

    # матриця профілювання претендентів M_Q (7x6): рядки - характеристики y1..y7, стовпці - претенденти
    M_Q = np.array([
        [0.3, 0.9, 0.8, 0.4, 0.7, 0.3],
        [0.7, 0.5, 0.9, 0.4, 0.8, 0.5],
        [0.6, 0.9, 0.5, 0.7, 0.7, 0.4],
        [0.5, 0.7, 0.4, 0.9, 0.5, 0.4],
        [0.9, 0.4, 0.6, 0.5, 0.7, 0.8],
        [0.9, 0.2, 0.3, 0.2, 0.6, 0.7],
        [0.5, 0.6, 0.7, 0.9, 0.7, 0.4],
    ])

    R_maxmin = max_min_composition(M_S, M_Q)
    R_maxprod = max_prod_composition(M_S, M_Q)

    print_matrix("Максимінна композиція R1 = S o Q (max-min)", R_maxmin, professions, candidates)
    print_matrix("Максимультиплікативна композиція R2 = S * Q (max-prod)", R_maxprod, professions, candidates)

    # переваги і недоліки для кожного претендента (по стовпцях)
    print("\nРекомендації для кожного претендента:")
    for k in range(len(candidates)):
        best_mm, max_mm, worst_mm, min_mm = find_best_and_worst(R_maxmin[:, k], professions)
        best_mp, max_mp, worst_mp, min_mp = find_best_and_worst(R_maxprod[:, k], professions)
        print(f"  {candidates[k]}:")
        print(
            f"    max-min:  перевага - {', '.join(best_mm)} ({max_mm:.2f}); "
            f"недолік - {', '.join(worst_mm)} ({min_mm:.2f})"
        )
        print(
            f"    max-prod: перевага - {', '.join(best_mp)} ({max_mp:.2f}); "
            f"недолік - {', '.join(worst_mp)} ({min_mp:.2f})"
        )

    # переваги і недоліки претендентів за кожною спеціальністю (по рядках)
    print("\nОцінка претендентів за спеціальностями:")
    for i in range(len(professions)):
        best_mm, max_mm, worst_mm, min_mm = find_best_and_worst(R_maxmin[i, :], candidates)
        best_mp, max_mp, worst_mp, min_mp = find_best_and_worst(R_maxprod[i, :], candidates)
        print(f"  {professions[i]}:")
        print(
            f"    max-min:  найкращий - {', '.join(best_mm)} ({max_mm:.2f}); "
            f"найслабший - {', '.join(worst_mm)} ({min_mm:.2f})"
        )
        print(
            f"    max-prod: найкращий - {', '.join(best_mp)} ({max_mp:.2f}); "
            f"найслабший - {', '.join(worst_mp)} ({min_mp:.2f})"
        )

    # порівняння матриць двох композицій
    diff = R_maxmin - R_maxprod
    print(f"\nСередня різниця (R1 - R2): {np.mean(diff):.3f}")
    print(f"Мінімальна різниця: {np.min(diff):.3f}, максимальна різниця: {np.max(diff):.3f}")

    # теплові карти обох композицій
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    matrices = [R_maxmin, R_maxprod]
    titles = [
        "Максимінна композиція (max-min)",
        "Максимультиплікативна композиція (max-prod)",
    ]

    for idx in range(2):
        ax = axes[idx]
        mat = matrices[idx]
        im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(candidates)))
        ax.set_xticklabels(candidates, rotation=25, ha="right")
        ax.set_yticks(range(len(professions)))
        ax.set_yticklabels(professions)
        ax.set_title(titles[idx])
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                text_color = "white" if mat[i, j] > 0.65 else "black"
                ax.text(
                    j, i, f"{mat[i, j]:.2f}",
                    ha="center", va="center", color=text_color, fontweight="bold"
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Результати композиції нечітких відношень S і Q")
    plt.tight_layout()

    # порівняння найвищої оцінки кожного претендента за двома методами
    best_scores_mm = []
    best_scores_mp = []
    for k in range(len(candidates)):
        best_scores_mm.append(np.max(R_maxmin[:, k]))
        best_scores_mp.append(np.max(R_maxprod[:, k]))

    x = np.arange(len(candidates))
    width = 0.35

    plt.figure(figsize=(9, 4.6))
    plt.bar(x - width / 2, best_scores_mm, width, label="max-min", color="#2E7D32")
    plt.bar(x + width / 2, best_scores_mp, width, label="max-prod", color="#1976D2")

    for i in range(len(candidates)):
        plt.text(
            x[i] - width / 2, best_scores_mm[i] + 0.02,
            f"{best_scores_mm[i]:.2f}", ha="center", fontsize=9
        )
        plt.text(
            x[i] + width / 2, best_scores_mp[i] + 0.02,
            f"{best_scores_mp[i]:.2f}", ha="center", fontsize=9
        )

    plt.xticks(x, candidates)
    plt.ylim(0, 1.05)
    plt.ylabel("Найвищий ступінь відповідності")
    plt.title("Порівняння максимальних оцінок претендентів (max-min vs max-prod)")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
