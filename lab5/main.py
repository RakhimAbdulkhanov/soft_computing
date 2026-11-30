import numpy as np
import matplotlib.pyplot as plt


# максимінна композиція двох квадратних нечітких відношень
def max_min_compose(A, B):
    n = A.shape[0]
    res = np.zeros((n, n), dtype=float)
    for i in range(n):
        for k in range(n):
            res[i, k] = np.max(np.minimum(A[i, :], B[:, k]))
    return res


# перевірка рефлексивності та симетричності відношення толерантності
def check_tolerance(Q):
    reflexive = bool(np.allclose(np.diag(Q), 1.0))
    symmetric = bool(np.allclose(Q, Q.T))
    return reflexive, symmetric


# перевірка транзитивності (Q o Q <= Q)
def is_transitive(Q):
    Q2 = max_min_compose(Q, Q)
    return bool(np.all(Q2 <= Q + 1e-12))


# алгоритм транзитивного замикання Q* = Q U Q^2 U ... U Q^k
def transitive_closure(Q):
    current = Q.copy()
    steps = 1
    while True:
        next_mat = np.maximum(current, max_min_compose(current, Q))
        if np.allclose(next_mat, current, atol=1e-12):
            break
        current = next_mat
        steps += 1
    return current, steps


# метрики ефективності комунікації по позадіагональних парах
def comm_metrics(Q, Q_star):
    n = Q.shape[0]
    mask = ~np.eye(n, dtype=bool)
    mean_before = float(np.mean(Q[mask]))
    mean_after = float(np.mean(Q_star[mask]))
    min_after = float(np.min(Q_star[mask]))
    strong_share = float(np.mean(Q_star[mask] >= 0.6) * 100.0)
    return mean_before, mean_after, min_after, strong_share


def print_matrix(title, mat, labels):
    print(f"\n{title}:")
    print(f"{'':8s}" + "".join(f"{lbl:>8s}" for lbl in labels))
    for lbl, row in zip(labels, mat):
        print(f"{lbl:8s}" + "".join(f"{v:8.2f}" for v in row))


def main():
    # сукупність 1: академічна група студентів (6 осіб, дві дружні підгрупи з містками)
    students = ["x1", "x2", "x3", "x4", "x5", "x6"]
    Q_students = np.array([
        [1.0, 0.9, 0.6, 0.2, 0.0, 0.0],
        [0.9, 1.0, 0.8, 0.3, 0.5, 0.0],
        [0.6, 0.8, 1.0, 0.7, 0.2, 0.1],
        [0.2, 0.3, 0.7, 1.0, 0.8, 0.7],
        [0.0, 0.5, 0.2, 0.8, 1.0, 0.9],
        [0.0, 0.0, 0.1, 0.7, 0.9, 1.0],
    ])

    # сукупність 2: робочий колектив з двох відділів зі слабким зв'язком між ними
    workers = ["y1", "y2", "y3", "y4", "y5", "y6"]
    Q_workers = np.array([
        [1.0, 0.9, 0.7, 0.0, 0.0, 0.0],
        [0.9, 1.0, 0.8, 0.0, 0.0, 0.0],
        [0.7, 0.8, 1.0, 0.3, 0.1, 0.0],
        [0.0, 0.0, 0.3, 1.0, 0.8, 0.6],
        [0.0, 0.0, 0.1, 0.8, 1.0, 0.9],
        [0.0, 0.0, 0.0, 0.6, 0.9, 1.0],
    ])

    groups = [
        ("Академічна група студентів", Q_students, students),
        ("Робочий колектив (два відділи)", Q_workers, workers),
    ]

    results = []
    for name, Q, labels in groups:
        refl, sym = check_tolerance(Q)
        trans_before = is_transitive(Q)
        Q_star, steps = transitive_closure(Q)
        trans_after = is_transitive(Q_star)
        m_before, m_after, m_min, strong_pct = comm_metrics(Q, Q_star)
        results.append((name, Q, Q_star, labels, steps, m_before, m_after, m_min, strong_pct))

        print(f"=== {name} ===")
        print(f"Рефлексивність: {refl}, Симетричність: {sym}, Транзитивність до замикання: {trans_before}")
        print(f"Транзитивне замикання знайдено за {steps} крок(ів), транзитивність після: {trans_after}")
        print_matrix("Вихідне відношення Q", Q, labels)
        print_matrix("Транзитивне замикання Q*", Q_star, labels)
        print(
            f"Середня ефективність: {m_before:.3f} -> {m_after:.3f} (приріст +{m_after - m_before:.3f}) | "
            f"Мін. зв'язок: {m_min:.2f} | Пар >= 0.6: {strong_pct:.1f}%\n"
        )

    # графік 1: теплові карти Q та Q* для обох сукупностей
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for row_idx, (name, Q, Q_star, labels, steps, *_) in enumerate(results):
        for col_idx, (mat, subtitle) in enumerate([
            (Q, f"{name}: вихідне Q"),
            (Q_star, f"{name}: замикання Q* (кроків: {steps})"),
        ]):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels)
            ax.set_title(subtitle, fontsize=10)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    color = "white" if mat[i, j] > 0.6 else "black"
                    ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Ефективність комунікації до та після транзитивного замикання", fontsize=12)
    plt.tight_layout()

    # графік 2: порівняння інтегральних показників двох груп
    plt.figure(figsize=(8, 4.5))
    metric_names = ["Середня в Q", "Середня в Q*", "Мін. зв'язок Q*"]
    g1_vals = [results[0][5], results[0][6], results[0][7]]
    g2_vals = [results[1][5], results[1][6], results[1][7]]
    x_pos = np.arange(len(metric_names))
    bar_w = 0.35

    b1 = plt.bar(x_pos - bar_w / 2, g1_vals, width=bar_w, color="#2E86C1", label="Академічна група")
    b2 = plt.bar(x_pos + bar_w / 2, g2_vals, width=bar_w, color="#E67E22", label="Робочий колектив")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(x_pos, metric_names)
    plt.ylim(0, 1.05)
    plt.ylabel("Ступінь ефективності")
    plt.title("Порівняння ефективності комунікації в двох сукупностях людей")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
