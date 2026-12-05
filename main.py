import numpy as np
from collections import Counter

try:
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

def block1():
    print("=== БЛОК 1: Незгрупована вибірка та ECDF ===")
    X_raw = np.array([
        23.4, 18.2, 25.1, 21.0, 18.2, 29.5, 23.4, 21.0, 27.8, 18.2,
        23.4, 25.1, 31.0, 21.0, 23.4, 19.8, 27.8, 23.4, 21.0, 25.1
    ])
    n = len(X_raw)
    X_sorted = np.sort(X_raw)
    counts = Counter(X_sorted)
    unique_vals = sorted(counts.keys())

    mean = np.mean(X_raw)
    s2 = np.var(X_raw, ddof=0)
    S2 = np.var(X_raw, ddof=1)
    S = np.std(X_raw, ddof=1)
    median = np.median(X_raw)
    mode = max(counts.items(), key=lambda kv: kv[1])[0]
    R = X_sorted[-1] - X_sorted[0]
    V = (S / mean) * 100

    print("Ранжований ряд:", [float(x) for x in X_sorted])
    cum_w = 0.0
    for x in unique_vals:
        ni = counts[x]
        wi = ni / n
        cum_w += wi
        print(f"x={x:.1f} | n_i={ni} | w_i={wi:.2f} | F*(x)={cum_w:.2f}")
    print(f"x_bar={mean:.4f} | s^2={s2:.4f} | S^2={S2:.4f} | S={S:.4f}")
    print(f"median={median:.4f} | mode={mode:.1f} | R={R:.1f} | V={V:.2f}%")

    if HAS_PLOT:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        x_ecdf = np.concatenate(([unique_vals[0] - 2.0], unique_vals, [unique_vals[-1] + 2.0]))
        cum_counts = np.cumsum([counts[x] for x in unique_vals]) / n
        y_ecdf = np.concatenate(([0.0], cum_counts, [1.0]))
        ax.step(x_ecdf, y_ecdf, where='post', color='#4C72B0', linewidth=2.2, label='Емпірична функція $F^*_n(x)$')
        ax.scatter(unique_vals, cum_counts, color='#C44E52', zorder=5, s=35)
        ax.set_title('Блок 1. Емпірична функція розподілу (ECDF) затримок функції (n = 20)')
        ax.set_xlabel('Затримка x, мс')
        ax.set_ylabel('$F^*_n(x)$')
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('block1_ecdf.png', dpi=150)
        plt.close(fig)

def blocks_2_3_4():
    np.random.seed(42)

    print("\n=== БЛОК 2 (Варіант 2: RAM сервера, n=200) ===")
    n2 = 200
    X2 = np.random.normal(1024, 128, n2)
    k2 = 8
    x_min2, x_max2 = np.min(X2), np.max(X2)
    h2 = (x_max2 - x_min2) / k2
    bins2 = np.linspace(x_min2, x_max2, k2 + 1)
    ni2, _ = np.histogram(X2, bins=bins2)
    wi2 = ni2 / n2
    pi2 = wi2 / h2
    mid2 = (bins2[:-1] + bins2[1:]) / 2.0

    mean2_raw = np.mean(X2)
    S2_raw = np.var(X2, ddof=1)
    S_raw = np.std(X2, ddof=1)
    mean2_grp = np.sum(ni2 * mid2) / n2
    S2_grp = np.sum(ni2 * (mid2 - mean2_grp) ** 2) / (n2 - 1)
    S_grp = np.sqrt(S2_grp)

    print(f"x_min={x_min2:.2f} | x_max={x_max2:.2f} | h={h2:.2f}")
    for i in range(k2):
        br = "]" if i == k2 - 1 else ")"
        print(f"[{bins2[i]:.2f}; {bins2[i+1]:.2f}{br} | mid={mid2[i]:.2f} | n_i={ni2[i]:<2} | w_i={wi2[i]:.4f} | p_i={pi2[i]:.6f}")
    print(f"Незгруповані: x_bar={mean2_raw:.2f}, S^2={S2_raw:.2f}, S={S_raw:.2f}")
    print(f"Згруповані:   x_bar={mean2_grp:.2f}, S^2={S2_grp:.2f}, S={S_grp:.2f}")

    if HAS_PLOT:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(mid2, pi2, width=h2, alpha=0.6, color='#4C72B0', edgecolor='white', linewidth=1.0, label='Гістограма щільності ($w_i / h$)')
        ax.plot(mid2, pi2, color='#C44E52', marker='o', linewidth=2.2, markersize=6, label='Полігон щільностей частот')
        ax.axvline(mean2_raw, color='green', linestyle='--', linewidth=1.6, label=f'Середнє $\\bar{{x}}$ = {mean2_raw:.1f} MB')
        ax.set_title('Блок 2 (Варіант 2). Гістограма щільності та полігон частот RAM сервера (n = 200)')
        ax.set_xlabel('Використання RAM, MB')
        ax.set_ylabel('Щільність відносної частоти $p_i = w_i / h$')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('block2_hist_polygon.png', dpi=150)
        plt.close(fig)

    print("\n=== БЛОК 3: Детекція та фільтрація аномалій ===")
    threshold_anom = mean2_raw + 5 * S_raw
    outliers_added = np.random.uniform(threshold_anom + 20, threshold_anom + 400, 10)
    X_dirty = np.concatenate((X2, outliers_added))

    q1_o, q3_o = np.percentile(X2, [25, 75])
    iqr_orig = q3_o - q1_o

    mean_dirty = np.mean(X_dirty)
    S_dirty = np.std(X_dirty, ddof=1)
    med_dirty = np.median(X_dirty)
    q1_d, q3_d = np.percentile(X_dirty, [25, 75])
    iqr_dirty = q3_d - q1_d
    low_bound = q1_d - 1.5 * iqr_dirty
    high_bound = q3_d + 1.5 * iqr_dirty

    X_clean = X_dirty[(X_dirty >= low_bound) & (X_dirty <= high_bound)]
    q1_c, q3_c = np.percentile(X_clean, [25, 75])
    iqr_clean = q3_c - q1_c

    print(f"Orig  (n={len(X2)}): x_bar={mean2_raw:.2f} | S={S_raw:.2f} | med={np.median(X2):.2f} | IQR={iqr_orig:.2f}")
    print(f"Dirty (n={len(X_dirty)}): x_bar={mean_dirty:.2f} | S={S_dirty:.2f} | med={med_dirty:.2f} | IQR={iqr_dirty:.2f}")
    print(f"Межі Boxplot: [{low_bound:.2f}; {high_bound:.2f}], видалено: {len(X_dirty) - len(X_clean)}")
    print(f"Clean (n={len(X_clean)}): x_bar={np.mean(X_clean):.2f} | S={np.std(X_clean, ddof=1):.2f} | med={np.median(X_clean):.2f} | IQR={iqr_clean:.2f}")

    if HAS_PLOT:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
        ax1.boxplot(X_dirty, vert=True, patch_artist=True,
                    boxprops=dict(facecolor='#4C72B0', alpha=0.6),
                    flierprops=dict(marker='o', markerfacecolor='#C44E52', markersize=6))
        ax1.axhline(high_bound, color='red', linestyle='--', linewidth=1.3, label=f'Верхня межа = {high_bound:.1f}')
        ax1.axhline(low_bound, color='orange', linestyle='--', linewidth=1.3, label=f'Нижня межа = {low_bound:.1f}')
        ax1.set_title('До фільтрації (n = 210, з викидами)')
        ax1.set_ylabel('RAM, MB')
        ax1.set_xticks([1])
        ax1.set_xticklabels(['X_dirty'])
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8.5)

        ax2.boxplot(X_clean, vert=True, patch_artist=True,
                    boxprops=dict(facecolor='#55A868', alpha=0.6))
        ax2.set_title(f'Після фільтрації (n = {len(X_clean)}, очищена)')
        ax2.set_ylabel('RAM, MB')
        ax2.set_xticks([1])
        ax2.set_xticklabels(['X_clean'])
        ax2.grid(True, alpha=0.3)

        fig.suptitle('Блок 3. Boxplot-аналіз та фільтрація аномальних вимірів RAM')
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig('block3_boxplot.png', dpi=150)
        plt.close(fig)

    print("\n=== БЛОК 4 (Варіант 5: Юніт-тести CI/CD, n=250) ===")
    n4 = 250
    fast_tests = np.clip(np.random.normal(120, 25, 235), 20, None)
    slow_tests = np.random.uniform(280, 650, 15)
    X4 = np.concatenate((fast_tests, slow_tests))
    np.random.shuffle(X4)

    q1_4, q3_4 = np.percentile(X4, [25, 75])
    iqr_4 = q3_4 - q1_4
    slow_thresh = q3_4 + 1.5 * iqr_4
    slow_detected = X4[X4 > slow_thresh]
    X4_clean = X4[X4 <= slow_thresh]

    print(f"Q1={q1_4:.2f} | Q3={q3_4:.2f} | IQR={iqr_4:.2f} | Поріг={slow_thresh:.2f} мс")
    print(f"До видалення    (n={n4}): x_bar={np.mean(X4):.2f} | med={np.median(X4):.2f} | S^2={np.var(X4, ddof=1):.2f} | S={np.std(X4, ddof=1):.2f}")
    print(f"Після видалення (n={len(X4_clean)}): x_bar={np.mean(X4_clean):.2f} | med={np.median(X4_clean):.2f} | S^2={np.var(X4_clean, ddof=1):.2f} | S={np.std(X4_clean, ddof=1):.2f}")

    if HAS_PLOT:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.hist(X4_clean, bins=20, alpha=0.7, color='#4C72B0', edgecolor='white', label=f'Штатні тести (n = {len(X4_clean)})')
        ax.hist(slow_detected, bins=12, alpha=0.8, color='#C44E52', edgecolor='white', label=f'Повільні тести > {slow_thresh:.1f} мс (n = {len(slow_detected)})')
        ax.axvline(slow_thresh, color='black', linestyle='--', linewidth=1.8, label=f'Поріг $Q_3 + 1.5 \\cdot IQR$ = {slow_thresh:.1f} мс')
        ax.set_title('Блок 4 (Варіант 5). Гістограма тривалості юніт-тестів CI/CD (n = 250)')
        ax.set_xlabel('Тривалість тесту, мс')
        ax.set_ylabel('Кількість тестів (частота)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('block4_ci_tests.png', dpi=150)
        plt.close(fig)

if __name__ == "__main__":
    block1()
    blocks_2_3_4()
