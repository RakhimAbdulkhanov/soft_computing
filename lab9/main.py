import numpy as np
import matplotlib.pyplot as plt


# цільова нелінійна функція двох змінних
def target_func(x1, x2):
    return np.sin(x1) * np.cos(x2) + 0.2 * x1 - 0.1 * x2**2


# формуємо вибірки у вигляді матриць m x (n+1): [x1, x2, y]
def build_datasets():
    g_trn = np.linspace(-2.0, 2.0, 11)
    x1_t, x2_t = np.meshgrid(g_trn, g_trn)
    xt1, xt2 = x1_t.ravel(), x2_t.ravel()
    trn = np.column_stack([xt1, xt2, target_func(xt1, xt2)])

    g_chk = np.linspace(-1.8, 1.8, 10)
    x1_c, x2_c = np.meshgrid(g_chk, g_chk)
    xc1, xc2 = x1_c.ravel(), x2_c.ravel()
    chk = np.column_stack([xc1, xc2, target_func(xc1, xc2)])

    rng = np.random.default_rng(42)
    x_tst = rng.uniform(-2.0, 2.0, size=(50, 2))
    y_tst = target_func(x_tst[:, 0], x_tst[:, 1])
    tst = np.column_stack([x_tst[:, 0], x_tst[:, 1], y_tst])
    return trn, chk, tst


# 5-шарова мережа ANFIS типу Сугено першого порядку з гаусовими ФП
class SugenoANFIS:
    def __init__(self, n_mf=(3, 3), bounds=((-2.0, 2.0), (-2.0, 2.0))):
        self.k1, self.k2 = n_mf
        self.n_rules = self.k1 * self.k2
        self.c1 = np.linspace(bounds[0][0], bounds[0][1], self.k1)
        self.c2 = np.linspace(bounds[1][0], bounds[1][1], self.k2)
        s1_init = (bounds[0][1] - bounds[0][0]) / (2.0 * max(self.k1 - 1, 1))
        s2_init = (bounds[1][1] - bounds[1][0]) / (2.0 * max(self.k2 - 1, 1))
        self.s1 = np.full(self.k1, s1_init)
        self.s2 = np.full(self.k2, s2_init)
        self.theta = np.zeros(3 * self.n_rules)

    def forward(self, X):
        x1, x2 = X[:, 0:1], X[:, 1:2]
        # шар 1: фазифікація гаусовими функціями приналежності
        mu1 = np.exp(-0.5 * ((x1 - self.c1) / self.s1) ** 2)
        mu2 = np.exp(-0.5 * ((x2 - self.c2) / self.s2) ** 2)
        # шар 2: сили спрацювання правил (добуток)
        W = (mu1[:, :, None] * mu2[:, None, :]).reshape(-1, self.n_rules)
        # шар 3: нормування ваг правил
        S = np.sum(W, axis=1, keepdims=True) + 1e-12
        W_bar = W / S
        # шар 4: лінійні консеквенти Сугено f_k = p_k*x1 + q_k*x2 + r_k
        A = np.empty((X.shape[0], 3 * self.n_rules))
        A[:, 0::3] = W_bar * x1
        A[:, 1::3] = W_bar * x2
        A[:, 2::3] = W_bar
        p, q, r = self.theta[0::3], self.theta[1::3], self.theta[2::3]
        f = x1 * p + x2 * q + r
        # шар 5: сумарний вихід мережі
        y_hat = np.sum(W_bar * f, axis=1)
        return y_hat, (mu1, mu2, W, S, W_bar, A, f)

    # прямий прохід гібридного навчання: регуляризований МНК для лінійних параметрів
    def solve_lse(self, X, y, reg=1e-4):
        _, (_, _, _, _, _, A, _) = self.forward(X)
        AtA = A.T @ A + reg * np.eye(A.shape[1])
        self.theta = np.linalg.solve(AtA, A.T @ y)

    # точні аналітичні градієнти функції втрат MSE по всіх параметрах
    def gradients(self, X, y):
        n = X.shape[0]
        x1, x2 = X[:, 0:1], X[:, 1:2]
        y_hat, (mu1, mu2, _, S, _, A, f) = self.forward(X)
        err = (y_hat - y) / n
        g_theta = A.T @ err
        dL_dW = (err[:, None] / S) * (f - y_hat[:, None])
        dL_dW_3d = dL_dW.reshape(n, self.k1, self.k2)
        dL_dmu1 = np.sum(dL_dW_3d * mu2[:, None, :], axis=2)
        dL_dmu2 = np.sum(dL_dW_3d * mu1[:, :, None], axis=1)
        g_c1 = np.sum(dL_dmu1 * mu1 * (x1 - self.c1) / (self.s1 ** 2), axis=0)
        g_s1 = np.sum(dL_dmu1 * mu1 * ((x1 - self.c1) ** 2) / (self.s1 ** 3), axis=0)
        g_c2 = np.sum(dL_dmu2 * mu2 * (x2 - self.c2) / (self.s2 ** 2), axis=0)
        g_s2 = np.sum(dL_dmu2 * mu2 * ((x2 - self.c2) ** 2) / (self.s2 ** 3), axis=0)
        return g_c1, g_s1, g_c2, g_s2, g_theta

    # навчання методом hybrid (LSE + GD) або backprop (чистий GD)
    def train(
        self, X_trn, y_trn, X_chk, y_chk,
        method="hybrid", epochs=50, step_size=0.05, err_tol=0.0,
    ):
        trn_hist, chk_hist = [], []
        step = step_size
        dec_streak = 0
        prev_rmse = np.inf
        for _ in range(epochs):
            if method == "hybrid":
                self.solve_lse(X_trn, y_trn)
            yh_t, _ = self.forward(X_trn)
            yh_c, _ = self.forward(X_chk)
            rt = float(np.sqrt(np.mean((yh_t - y_trn) ** 2)))
            rc = float(np.sqrt(np.mean((yh_c - y_chk) ** 2)))
            trn_hist.append(rt)
            chk_hist.append(rc)
            if rt <= err_tol:
                break
            g_c1, g_s1, g_c2, g_s2, g_th = self.gradients(X_trn, y_trn)
            if method == "hybrid":
                gvec = np.concatenate([g_c1, g_s1, g_c2, g_s2])
            else:
                gvec = np.concatenate([g_c1, g_s1, g_c2, g_s2, g_th])
            gnorm = float(np.linalg.norm(gvec)) + 1e-12
            self.c1 -= step * g_c1 / gnorm
            self.s1 = np.clip(self.s1 - step * g_s1 / gnorm, 0.25, 4.0)
            self.c2 -= step * g_c2 / gnorm
            self.s2 = np.clip(self.s2 - step * g_s2 / gnorm, 0.25, 4.0)
            if method == "backprop":
                self.theta -= step * g_th / gnorm
            # адаптивне регулювання кроку за правилом Джанга
            if rt < prev_rmse:
                dec_streak += 1
                if dec_streak >= 4:
                    step *= 1.1
                    dec_streak = 0
            else:
                step *= 0.7
                dec_streak = 0
            prev_rmse = rt
        if method == "hybrid":
            self.solve_lse(X_trn, y_trn)
        return np.array(trn_hist), np.array(chk_hist)

    def predict(self, X):
        y_hat, _ = self.forward(X)
        return y_hat

    # розгорнутий висновок по всіх правилах для чіткого входу (аналог Rule Viewer)
    def inspect_rules(self, x1_val, x2_val):
        X = np.array([[x1_val, x2_val]])
        y_hat, (_, _, W, _, W_bar, _, f) = self.forward(X)
        rows = []
        idx = 0
        for i in range(self.k1):
            for j in range(self.k2):
                w_k = float(W[0, idx])
                wb_k = float(W_bar[0, idx])
                f_k = float(f[0, idx])
                row = (idx + 1, f"A{i + 1}", f"B{j + 1}", w_k, wb_k, f_k, wb_k * f_k)
                rows.append(row)
                idx += 1
        return float(y_hat[0]), rows


def calc_metrics(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))
    ss_res = np.sum((y_pred - y_true) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return rmse, mae, float(1.0 - ss_res / ss_tot)


def fmt_arr(arr):
    vals = [0.0 if abs(v) < 5e-4 else float(v) for v in arr]
    return "[" + ", ".join(f"{v:.3f}" for v in vals) + "]"


def main():
    trn, chk, tst = build_datasets()
    X_trn, y_trn = trn[:, :2], trn[:, 2]
    X_chk, y_chk = chk[:, :2], chk[:, 2]
    X_tst, y_tst = tst[:, :2], tst[:, 2]

    print(f"Вибірки: Training {trn.shape}, Checking {chk.shape}, Testing {tst.shape}")
    print("Цільова функція: y(x1, x2) = sin(x1)*cos(x2) + 0.2*x1 - 0.1*x2^2")

    # зберігаємо початкові ФП для подальшого порівняння
    init_ref = SugenoANFIS(n_mf=(3, 3))
    c1_init, s1_init = init_ref.c1.copy(), init_ref.s1.copy()
    c2_init, s2_init = init_ref.c2.copy(), init_ref.s2.copy()

    # навчання трьох конфігурацій ANFIS (50 епох, Error Tolerance = 0)
    epochs = 50
    model_h3 = SugenoANFIS(n_mf=(3, 3))
    h3_trn, h3_chk = model_h3.train(
        X_trn, y_trn, X_chk, y_chk, method="hybrid", epochs=epochs,
    )

    model_b3 = SugenoANFIS(n_mf=(3, 3))
    b3_trn, b3_chk = model_b3.train(
        X_trn, y_trn, X_chk, y_chk, method="backprop", epochs=epochs,
    )

    model_h2 = SugenoANFIS(n_mf=(2, 2))
    h2_trn, h2_chk = model_h2.train(
        X_trn, y_trn, X_chk, y_chk, method="hybrid", epochs=epochs,
    )

    configs = [
        ("Hybrid 3x3 (9 правил, 39 пар.)", model_h3),
        ("Backprop 3x3 (9 правил, 39 пар.)", model_b3),
        ("Hybrid 2x2 (4 правила, 20 пар.)", model_h2),
    ]
    print("\nПорівняння навчених моделей ANFIS (50 епох):")
    hdr = f"{'Конфігурація':<34s} {'Trn RMSE':>9s} {'Chk RMSE':>9s}"
    print(f"{hdr} {'Tst RMSE':>9s} {'Tst R2':>9s}")
    for name, mdl in configs:
        rt, _, _ = calc_metrics(y_trn, mdl.predict(X_trn))
        rc, _, _ = calc_metrics(y_chk, mdl.predict(X_chk))
        rs, _, r2s = calc_metrics(y_tst, mdl.predict(X_tst))
        print(f"{name:<34s} {rt:9.5f} {rc:9.5f} {rs:9.5f} {r2s:9.6f}")

    print("\nПараметри гаусових ФП моделі Hybrid 3x3 до та після навчання:")
    print(f"x1 центри: {fmt_arr(c1_init)} -> {fmt_arr(model_h3.c1)}")
    print(f"x1 ширини: {fmt_arr(s1_init)} -> {fmt_arr(model_h3.s1)}")
    print(f"x2 центри: {fmt_arr(c2_init)} -> {fmt_arr(model_h3.c2)}")
    print(f"x2 ширини: {fmt_arr(s2_init)} -> {fmt_arr(model_h3.s2)}")

    # перевірка нечіткого висновку на чіткій точці поза сітками (Rule Viewer)
    qx1, qx2 = 0.75, -0.65
    y_true_q = float(target_func(qx1, qx2))
    y_pred_q, rule_rows = model_h3.inspect_rules(qx1, qx2)
    print(f"\nНечіткий висновок (Rule Viewer) для входу (x1={qx1}, x2={qx2}):")
    print(f"{'Правило':<12s} {'w_k':>9s} {'w_bar_k':>9s} {'f_k':>10s} {'w_bar*f_k':>11s}")
    for r_id, a_l, b_l, w_k, wb_k, f_k, contrib in rule_rows:
        print(f"R{r_id} ({a_l},{b_l})  {w_k:9.5f} {wb_k:9.5f} {f_k:10.5f} {contrib:11.5f}")
    err_q = abs(y_true_q - y_pred_q)
    print(
        f"Прогноз y_hat = {y_pred_q:.6f} | Точне y_true = {y_true_q:.6f} "
        f"| |похибка| = {err_q:.6f}"
    )

    # графік 1: криві навчання Hybrid vs Backprop
    ep_axis = np.arange(1, epochs + 1)
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.semilogy(ep_axis, b3_trn, color="#D97706", lw=2.0, label="Backprop 3x3 (Trn)")
    ax1.semilogy(
        ep_axis, b3_chk, color="#D97706", lw=1.7, ls="--", label="Backprop 3x3 (Chk)",
    )
    ax1.semilogy(
        ep_axis, h2_chk, color="#64748B", lw=1.7, ls=":", label="Hybrid 2x2 (Chk)",
    )
    ax1.semilogy(ep_axis, h3_trn, color="#1D4ED8", lw=2.2, label="Hybrid 3x3 (Trn)")
    ax1.semilogy(
        ep_axis, h3_chk, color="#059669", lw=1.9, ls="--", label="Hybrid 3x3 (Chk)",
    )
    ax1.set_title("Порівняння методів навчання (лог. шкала)")
    ax1.set_xlabel("Епоха навчання")
    ax1.set_ylabel("RMSE")
    ax1.grid(True, which="both", ls="--", alpha=0.45)
    ax1.legend(fontsize=8.5)

    ax2.plot(ep_axis, h3_trn, color="#1D4ED8", lw=2.2, label="Hybrid 3x3 (Training)")
    ax2.plot(
        ep_axis, h3_chk, color="#059669", lw=2.0, ls="--", label="Hybrid 3x3 (Checking)",
    )
    ax2.set_title("Детальна збіжність Hybrid 3x3")
    ax2.set_xlabel("Епоха навчання")
    ax2.set_ylabel("RMSE")
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(fontsize=9)
    fig1.suptitle("Динаміка помилки навчання та перевірки ANFIS", fontsize=12)
    fig1.tight_layout(rect=[0, 0, 1, 0.94])

    # графік 2: початкові та навчені гаусові ФП для x1 та x2
    xs = np.linspace(-2.2, 2.2, 300)
    colors = ["#2563EB", "#059669", "#DC2626"]
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.2, 4.2))
    mf_specs = [
        (axes2[0], c1_init, s1_init, model_h3.c1, model_h3.s1, "x1", "A"),
        (axes2[1], c2_init, s2_init, model_h3.c2, model_h3.s2, "x2", "B"),
    ]
    for ax, c0, s0, c1, s1, var_name, pref in mf_specs:
        for i in range(3):
            mu0 = np.exp(-0.5 * ((xs - c0[i]) / s0[i]) ** 2)
            mu1 = np.exp(-0.5 * ((xs - c1[i]) / s1[i]) ** 2)
            ax.plot(xs, mu0, color=colors[i], ls="--", alpha=0.65, lw=1.5,
                    label=f"{pref}{i + 1} поч.")
            ax.plot(xs, mu1, color=colors[i], lw=2.2, label=f"{pref}{i + 1} навч.")
        ax.set_title(f"Функції приналежності входу {var_name}")
        ax.set_xlabel(var_name)
        ax.set_ylabel(f"Ступінь приналежності mu({var_name})")
        ax.set_ylim(-0.04, 1.30)
        ax.grid(True, ls="--", alpha=0.45)
        ax.legend(loc="upper center", ncol=3, fontsize=7.8)
    fig2.suptitle("Адаптація параметрів шару 1 (Hybrid 3x3)", fontsize=12)
    fig2.tight_layout(rect=[0, 0, 1, 0.94])

    # графік 3: поверхні нечіткого висновку (Surface Viewer) та карта похибки
    grid = np.linspace(-2.0, 2.0, 41)
    G1, G2 = np.meshgrid(grid, grid)
    Z_true = target_func(G1, G2)
    pts_g = np.column_stack([G1.ravel(), G2.ravel()])
    Z_pred = model_h3.predict(pts_g).reshape(G1.shape)
    Z_err = np.abs(Z_true - Z_pred)

    fig3 = plt.figure(figsize=(13.2, 4.3))
    surf_specs = [
        (1, Z_true, "Цільова поверхня y(x1, x2)", "y"),
        (2, Z_pred, "Поверхня ANFIS (Hybrid 3x3)", "y_hat"),
    ]
    for pos, Z, title, zlbl in surf_specs:
        ax_s = fig3.add_subplot(1, 3, pos, projection="3d")
        ax_s.plot_surface(G1, G2, Z, cmap="viridis", edgecolor="none", alpha=0.92)
        ax_s.set_title(title, fontsize=10)
        ax_s.set_xlabel("x1")
        ax_s.set_ylabel("x2")
        ax_s.set_zlabel(zlbl)
        ax_s.view_init(elev=26, azim=-130)

    ax_s3 = fig3.add_subplot(1, 3, 3)
    cf = ax_s3.contourf(G1, G2, Z_err, levels=16, cmap="magma_r")
    ax_s3.scatter(
        [qx1], [qx2], color="#06B6D4", edgecolor="black", s=55,
        zorder=5, label="Тестова точка",
    )
    ax_s3.set_title("Абсолютна похибка |y - y_hat|", fontsize=10)
    ax_s3.set_xlabel("x1")
    ax_s3.set_ylabel("x2")
    ax_s3.legend(loc="upper right", fontsize=8.5)
    fig3.colorbar(cf, ax=ax_s3, fraction=0.046, pad=0.04)
    fig3.tight_layout(w_pad=1.6)

    # графік 4: деталізація висновку за правилами для чіткого входу (Rule Viewer)
    r_labels = [f"R{r[0]} ({r[1]},{r[2]})" for r in rule_rows]
    w_bars = [r[4] for r in rule_rows]
    contribs = [r[6] for r in rule_rows]
    y_pos = np.arange(len(r_labels))

    fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ax1.barh(y_pos, w_bars, color="#2563EB", alpha=0.88)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(r_labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(w_bars) * 1.24)
    ax1.set_xlabel("Нормована вага w_bar_k")
    ax1.set_title("Активація правил (шар 3)")
    ax1.grid(axis="x", ls="--", alpha=0.45)
    for idx, val in enumerate(w_bars):
        ax1.text(val + 0.005, idx, f"{val:.4f}", va="center", fontsize=8.5)

    bar_colors = ["#059669" if v >= 0 else "#DC2626" for v in contribs]
    ax2.barh(y_pos, contribs, color=bar_colors, alpha=0.88)
    ax2.axvline(0.0, color="black", lw=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(r_labels)
    ax2.invert_yaxis()
    c_span = max(abs(min(contribs)), abs(max(contribs)))
    ax2.set_xlim(-c_span * 1.32, c_span * 1.32)
    ax2.set_xlabel("Зважений внесок w_bar_k * f_k")
    ax2.set_title("Внески правил у вихід (шар 4)")
    ax2.grid(axis="x", ls="--", alpha=0.45)
    for idx, val in enumerate(contribs):
        offset = 0.012 if val >= 0 else -0.012
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, idx, f"{val:+.4f}", va="center", ha=ha, fontsize=8.5)

    fig4.suptitle(
        f"Rule Viewer для (x1={qx1}, x2={qx2}): "
        f"y_hat={y_pred_q:.5f}, y_true={y_true_q:.5f}",
        fontsize=11.5,
    )
    fig4.tight_layout(rect=[0, 0, 1, 0.94])

    plt.show()


if __name__ == "__main__":
    main()
