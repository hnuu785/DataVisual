"""
labdata.py — 실습용 데이터 생성기 (전부 오프라인, 네트워크 불필요)

외부 다운로드에 의존하지 않도록 모든 데이터를 코드로 만들거나
scikit-learn 내장 데이터셋만 사용합니다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "anscombe",
    "morph_to_shape",
    "SHAPES",
    "simpson",
    "training_logs",
    "model_zoo",
    "fairness_scores",
    "bimodal",
    "skewed",
    "ab_test",
    "sensor_drift",
]


# ---------------------------------------------------------------------------
# 1) Anscombe's quartet (Anscombe, 1973)
# ---------------------------------------------------------------------------
def anscombe() -> pd.DataFrame:
    """네 개의 데이터셋. 평균·분산·상관·회귀선이 거의 동일하다."""
    x1 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    y1 = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
    y2 = [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]
    y3 = [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]
    x4 = [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8]
    y4 = [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]
    frames = [
        pd.DataFrame({"dataset": "I", "x": x1, "y": y1}),
        pd.DataFrame({"dataset": "II", "x": x1, "y": y2}),
        pd.DataFrame({"dataset": "III", "x": x1, "y": y3}),
        pd.DataFrame({"dataset": "IV", "x": x4, "y": y4}),
    ]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 2) Same Stats, Different Graphs — 요약 통계를 유지한 채 모양만 바꾸기
#    (Matejka & Fitzmaurice, 2017 의 아이디어를 간단히 재구현)
# ---------------------------------------------------------------------------
def _segments_circle(n=64, cx=50, cy=50, r=30):
    t = np.linspace(0, 2 * np.pi, n + 1)
    pts = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
    return np.stack([pts[:-1], pts[1:]], axis=1)


def _segments_x():
    return np.array([
        [[20, 20], [80, 80]],
        [[20, 80], [80, 20]],
    ], dtype=float)


def _segments_hlines(ys=(20, 40, 60, 80)):
    return np.array([[[15, y], [85, y]] for y in ys], dtype=float)


def _segments_vlines(xs=(20, 40, 60, 80)):
    return np.array([[[x, 15], [x, 85]] for x in xs], dtype=float)


def _segments_star(points=5, cx=50, cy=52, r_out=34, r_in=14):
    ang = np.linspace(-np.pi / 2, 3 * np.pi / 2, 2 * points + 1)
    r = np.where(np.arange(2 * points + 1) % 2 == 0, r_out, r_in)
    pts = np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)]
    return np.stack([pts[:-1], pts[1:]], axis=1)


SHAPES = {
    "circle": _segments_circle(),
    "x": _segments_x(),
    "hlines": _segments_hlines(),
    "vlines": _segments_vlines(),
    "star": _segments_star(),
}


def _dist_to_segments(p, segs):
    """점 p와 여러 선분 집합 사이의 최소 거리."""
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
    proj = a + t[:, None] * ab
    return np.min(np.hypot(*(p - proj).T))


def _stats(xy):
    return np.array([
        xy[:, 0].mean(), xy[:, 1].mean(),
        xy[:, 0].std(ddof=1), xy[:, 1].std(ddof=1),
        np.corrcoef(xy[:, 0], xy[:, 1])[0, 1],
    ])


def morph_to_shape(xy, shape="circle", iters=60_000, decimals=2,
                   T0=0.4, T1=0.01, jitter=1.2, seed=0, verbose=False):
    """
    요약 통계(평균·표준편차·상관)를 소수점 `decimals`자리까지 유지하면서
    점 구름을 목표 도형으로 서서히 이동시킨다.

    Returns
    -------
    (모양이 바뀐 점들, 초기 통계, 최종 통계)
    """
    segs = SHAPES[shape] if isinstance(shape, str) else np.asarray(shape, float)
    rng = np.random.default_rng(seed)
    cur = np.array(xy, dtype=float, copy=True)
    target = np.round(_stats(cur), decimals)
    n = len(cur)

    for i in range(iters):
        T = T0 * (T1 / T0) ** (i / iters)          # 지수 냉각
        k = rng.integers(n)
        old = cur[k].copy()
        new = old + rng.normal(0, jitter, 2)

        d_old = _dist_to_segments(old, segs)
        d_new = _dist_to_segments(new, segs)
        # 가까워지면 무조건 수락, 멀어져도 온도에 따라 확률적으로 수락
        if not (d_new < d_old or rng.random() < np.exp(-(d_new - d_old) / max(T, 1e-9))):
            continue

        cur[k] = new
        if not np.array_equal(np.round(_stats(cur), decimals), target):
            cur[k] = old                            # 통계가 깨지면 되돌린다

    if verbose:
        print("초기:", target, "\n최종:", np.round(_stats(cur), decimals))
    return cur, target, np.round(_stats(cur), decimals)


def seed_cloud(n=142, seed=1):
    """morph_to_shape의 출발점이 되는 무작위 점 구름."""
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(20, 80, n), rng.uniform(20, 80, n)]


# ---------------------------------------------------------------------------
# 3) Simpson's paradox
# ---------------------------------------------------------------------------
def simpson(n_per_group=60, n_groups=4, seed=7) -> pd.DataFrame:
    """
    전체를 합치면 양의 상관, 그룹별로 보면 음의 상관이 되는 데이터.
    (예: 모델 크기 vs 성능 — 데이터셋 난이도가 숨은 교란변수)
    """
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        x0 = 10 + 12 * g
        y0 = 30 + 13 * g
        x = rng.normal(x0, 3.0, n_per_group)
        y = y0 - 0.55 * (x - x0) + rng.normal(0, 2.2, n_per_group)
        rows.append(pd.DataFrame({"group": f"G{g+1}", "x": x, "y": y}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# 4) 학습 곡선 (다중 시드)
# ---------------------------------------------------------------------------
def _curve(epochs, floor, speed, noise, rng, overfit_at=None, overfit_rate=0.0):
    t = np.arange(epochs)
    base = floor + (1.0 - floor) * np.exp(-t / speed)
    if overfit_at is not None:
        base = base + overfit_rate * np.clip(t - overfit_at, 0, None) / epochs
    return base + rng.normal(0, noise, epochs) * (0.4 + 0.6 * np.exp(-t / (2 * speed)))


def training_logs(model="baseline", n_seeds=5, epochs=60, seed=0) -> pd.DataFrame:
    """
    가짜 학습 로그. model에 따라 서로 다른 병리를 보인다.
      baseline  : 정상 수렴
      overfit   : val loss가 중간부터 상승
      unstable  : 시드별 분산이 매우 큼
      underfit  : 수렴이 느리고 높은 지점에서 멈춤
    """
    cfg = {
        "baseline": dict(tr=(0.18, 12, 0.010), va=(0.28, 12, 0.018), of=None, orate=0.0, sig=1.0),
        "overfit":  dict(tr=(0.05, 10, 0.008), va=(0.26, 10, 0.020), of=22, orate=0.55, sig=1.0),
        "unstable": dict(tr=(0.16, 12, 0.030), va=(0.30, 12, 0.045), of=None, orate=0.0, sig=4.0),
        "underfit": dict(tr=(0.52, 30, 0.010), va=(0.56, 30, 0.016), of=None, orate=0.0, sig=1.0),
    }[model]

    rows = []
    for s in range(n_seeds):
        rng = np.random.default_rng(1000 * seed + s)
        off = rng.normal(0, 0.02 * cfg["sig"])
        tr = _curve(epochs, cfg["tr"][0] + off, cfg["tr"][1], cfg["tr"][2] * cfg["sig"], rng)
        va = _curve(epochs, cfg["va"][0] + off, cfg["va"][1], cfg["va"][2] * cfg["sig"], rng,
                    overfit_at=cfg["of"], overfit_rate=cfg["orate"])
        acc = np.clip(1 - va * rng.uniform(0.85, 1.0), 0, 1)
        rows.append(pd.DataFrame({
            "model": model, "seed": s, "epoch": np.arange(epochs),
            "train_loss": np.clip(tr, 0.01, None),
            "val_loss": np.clip(va, 0.01, None),
            "val_acc": acc,
        }))
    return pd.concat(rows, ignore_index=True)


def all_training_logs(n_seeds=5, epochs=60) -> pd.DataFrame:
    return pd.concat(
        [training_logs(m, n_seeds, epochs, seed=i)
         for i, m in enumerate(["baseline", "overfit", "unstable", "underfit"])],
        ignore_index=True,
    )


# ---------------------------------------------------------------------------
# 5) 모델 비교용 (Pareto)
# ---------------------------------------------------------------------------
def model_zoo(n=18, seed=3) -> pd.DataFrame:
    """정확도 · 지연시간 · 파라미터 수 · 메모리 트레이드오프."""
    rng = np.random.default_rng(seed)
    params = np.exp(rng.uniform(np.log(5), np.log(700), n))        # M
    latency = 3 + 0.45 * params ** 0.75 * rng.uniform(0.7, 1.5, n)  # ms
    acc = 0.62 + 0.16 * np.log10(params) / np.log10(700) * 2 + rng.normal(0, 0.018, n)
    acc = np.clip(acc, 0.55, 0.96)
    return pd.DataFrame({
        "model": [f"M{i:02d}" for i in range(n)],
        "params_M": params.round(1),
        "latency_ms": latency.round(1),
        "accuracy": acc.round(4),
        "memory_GB": (params * 0.004 * rng.uniform(0.8, 1.4, n)).round(2),
        "family": rng.choice(["A", "B", "C"], n),
    })


def benchmark_matrix(n_models=5, n_datasets=12, seed=11) -> pd.DataFrame:
    """모델 × 데이터셋 성능 행렬 (CD diagram / 다중비교 실습용)."""
    rng = np.random.default_rng(seed)
    skill = np.array([0.0, 0.012, 0.018, 0.020, 0.031])[:n_models]
    diff = rng.uniform(0.55, 0.88, n_datasets)
    data = {}
    for i in range(n_models):
        data[f"Model{chr(65+i)}"] = np.clip(diff + skill[i] + rng.normal(0, 0.02, n_datasets), 0, 1)
    return pd.DataFrame(data, index=[f"D{j+1:02d}" for j in range(n_datasets)]).round(4)


# ---------------------------------------------------------------------------
# 6) 공정성 실습용
# ---------------------------------------------------------------------------
def fairness_scores(n=4000, seed=5) -> pd.DataFrame:
    """
    두 집단(A: 다수, B: 소수)의 위험 점수와 실제 라벨.
    집계 정확도는 비슷하지만 집단별 오류 구성이 다르다.
    """
    rng = np.random.default_rng(seed)
    group = rng.choice(["A", "B"], n, p=[0.8, 0.2])
    base = np.where(group == "A", 0.35, 0.50)          # 서로 다른 기저율
    y = rng.binomial(1, base)
    sep = np.where(group == "A", 1.45, 0.95)           # B 집단은 신호가 약함(데이터 부족)
    score = rng.normal(y * sep, 1.0)
    score = 1 / (1 + np.exp(-score))
    age = rng.integers(20, 70, n)
    return pd.DataFrame({"group": group, "y": y, "score": score,
                         "age_band": pd.cut(age, [19, 34, 49, 70],
                                            labels=["20-34", "35-49", "50-69"])})


# ---------------------------------------------------------------------------
# 7) 분포 · 비교 실습용 작은 생성기
# ---------------------------------------------------------------------------
def bimodal(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return np.r_[rng.normal(-1.6, 0.55, n // 2), rng.normal(1.7, 0.65, n - n // 2)]


def skewed(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng.lognormal(0.0, 0.75, n)


def ab_test(n=80, seed=2) -> pd.DataFrame:
    """같은 문항에 대한 두 모델의 점수 (paired 비교 실습용)."""
    rng = np.random.default_rng(seed)
    item = rng.normal(0.62, 0.18, n)                  # 문항 난이도(공통 요인)
    a = np.clip(item + rng.normal(0, 0.05, n), 0, 1)
    b = np.clip(item + 0.03 + rng.normal(0, 0.05, n), 0, 1)
    return pd.DataFrame({"item": np.arange(n), "ModelA": a, "ModelB": b})


def sensor_drift(n=520, seed=4) -> pd.DataFrame:
    """시간에 따라 분포가 변하는 배포 환경 데이터 (드리프트 실습용)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    shift = np.where(t < 300, 0, (t - 300) / 220 * 1.2)
    x = rng.normal(0 + shift, 1 + 0.3 * (t > 380))
    acc = np.clip(0.90 - 0.12 * shift + rng.normal(0, 0.02, n), 0, 1)
    return pd.DataFrame({"day": t, "feature": x, "accuracy": acc})
