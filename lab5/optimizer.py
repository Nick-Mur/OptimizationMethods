"""
Гибридный метод оптимизации: Островная модель ГА + PSO + DE с миграцией лучших решений, вариант № 20.
Автор: Мурашов Никита Александрович, группа K3341, поток МетОпт 1.2.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты миграций между островами: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяций островов: (nfe, подпись, точки (n, 2))
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    active_islands=("ga", "pso", "de"),  # активные острова (кольцо ГА -> PSO -> DE -> ГА)
    pop_per_island=30,                   # размер популяции на каждом острове
    migration_interval=10,               # интервал миграции (в поколениях)
    migration_count=2,                   # число мигрантов (лучшие особи -> вместо худших)
    # Остров ГА (вещественное кодирование)
    ga_elite=2,                          # число элитных особей
    ga_tournament=3,                     # размер турнира селекции
    ga_pc=0.9,                           # вероятность скрещивания BLX-alpha
    ga_blx_alpha=0.3,                    # параметр расширения BLX-alpha
    ga_pm=0.15,                          # вероятность мутации каждой координаты
    ga_sigma_start=0.12,                 # начальное СКО гауссовой мутации (доля ширины области)
    ga_sigma_end=0.005,                  # конечное СКО гауссовой мутации (доля ширины области)
    # Остров PSO (рой частиц)
    pso_w_start=0.9,                     # начальный коэффициент инерции
    pso_w_end=0.4,                       # конечный коэффициент инерции
    pso_c1=1.5,                          # когнитивный коэффициент
    pso_c2=1.5,                          # социальный коэффициент
    pso_vmax_frac=0.2,                   # ограничение скорости (доля ширины области)
    # Остров DE (дифференциальная эволюция rand/1/bin)
    de_F=0.6,                            # масштабный фактор мутации F
    de_CR=0.9,                           # вероятность биномиального скрещивания CR
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Все вызовы f идут только через eval."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f = f
        self.max_nfe = int(max_nfe)
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.span = self.hi - self.lo
        self.dim = self.lo.size
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x = None
        self.best_f = np.inf
        self.best_penalized = np.inf
        self.history = []
        self.best_path = []
        self.switches = []
        self.snapshots = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    @property
    def progress(self) -> float:
        return min(1.0, self.nfe / max(1, self.max_nfe))

    def reflect(self, x: np.ndarray) -> np.ndarray:
        """Отражение координат от границ прямоугольной области D."""
        y = np.asarray(x, dtype=float).copy()
        for j in range(self.dim):
            lo, hi = self.lo[j], self.hi[j]
            width = hi - lo
            if width <= 0.0:
                y[j] = lo
                continue
            if y[j] < lo or y[j] > hi:
                # Зеркальное отражение с защитой от далёкого вылета
                offset = (y[j] - lo) % (2.0 * width)
                if offset > width:
                    y[j] = hi - (offset - width)
                else:
                    y[j] = lo + offset
                if y[j] < lo:
                    y[j] = lo
                elif y[j] > hi:
                    y[j] = hi
        return y

    def violation(self, x: np.ndarray) -> float:
        return sum(max(0.0, float(g(x))) for g in self.constraints)

    def eval(self, x: np.ndarray) -> float:
        """Вычисление f(x) с отражением границ и штрафом за ограничения; inf при исчерпании бюджета."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.reflect(x)
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x) if self.constraints else 0.0
        val = fx + self.penalty * v
        if v == 0.0 and fx < self.best_f:
            self.best_f = fx
            self.best_x = x.copy()
            self.best_path.append(x.copy())
        elif self.best_x is None and val < self.best_penalized:
            self.best_penalized = val
            self.best_x = x.copy()
        self.history.append(self.best_f if np.isfinite(self.best_f) else val)
        return val

    def stage(self, name: str):
        self.switches.append((self.nfe, name))

    def snap(self, name: str, points: np.ndarray):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self) -> dict:
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2.0
        return {
            "x": x,
            "f": self.best_f if np.isfinite(self.best_f) else self.best_penalized,
            "nfe": self.nfe,
            "history": self.history,
            "best_path": np.array(self.best_path, dtype=float) if self.best_path else np.empty((0, self.dim)),
            "switches": self.switches,
            "snapshots": self.snapshots,
        }


# ------------------------------------------------------------- острова гибрида
class GAIsland:
    """Остров 1: вещественный генетический алгоритм (турнир, BLX-alpha, гауссова мутация, элитизм)."""

    name = "ga"

    def __init__(self, B: Budget, rng: np.random.Generator, size: int, p: dict):
        self.B = B
        self.rng = rng
        self.size = size
        self.elite = min(int(p["ga_elite"]), max(1, size - 1))
        self.tour = min(int(p["ga_tournament"]), size)
        self.pc = float(p["ga_pc"])
        self.alpha = float(p["ga_blx_alpha"])
        self.pm = float(p["ga_pm"])
        self.sigma_start = float(p["ga_sigma_start"])
        self.sigma_end = float(p["ga_sigma_end"])

        self.pop = rng.uniform(B.lo, B.hi, size=(size, B.dim))
        self.fit = np.full(size, np.inf)
        for i in range(size):
            if B.left <= 0:
                break
            self.fit[i] = B.eval(self.pop[i])

    def _select_parent(self) -> np.ndarray:
        idx = self.rng.integers(0, self.size, size=self.tour)
        best = idx[int(np.argmin(self.fit[idx]))]
        return self.pop[best]

    def step(self):
        B = self.B
        if B.left <= 0:
            return
        order = np.argsort(self.fit)
        new_pop = np.empty_like(self.pop)
        new_fit = np.full(self.size, np.inf)

        # Перенос элиты без повторного вычисления f
        e = self.elite
        new_pop[:e] = self.pop[order[:e]]
        new_fit[:e] = self.fit[order[:e]]

        sigma = (self.sigma_start + (self.sigma_end - self.sigma_start) * B.progress) * B.span

        i = e
        while i < self.size and B.left > 0:
            p1 = self._select_parent()
            p2 = self._select_parent()

            if self.rng.random() < self.pc:
                lo_c = np.minimum(p1, p2)
                hi_c = np.maximum(p1, p2)
                diff = hi_c - lo_c
                c1 = self.rng.uniform(lo_c - self.alpha * diff, hi_c + self.alpha * diff)
                c2 = self.rng.uniform(lo_c - self.alpha * diff, hi_c + self.alpha * diff)
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                if i >= self.size or B.left <= 0:
                    break
                mask = self.rng.random(B.dim) < self.pm
                if np.any(mask):
                    child = child + mask * self.rng.normal(0.0, sigma)
                child = B.reflect(child)
                new_pop[i] = child
                new_fit[i] = B.eval(child)
                i += 1

        if i < self.size:
            # Бюджет закончился на середине поколения — сохраняем лучших из старого поколения
            rest = self.size - i
            new_pop[i:] = self.pop[order[e:e + rest]]
            new_fit[i:] = self.fit[order[e:e + rest]]

        self.pop = new_pop
        self.fit = new_fit

    def best_migrants(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        idx = np.argsort(self.fit)[:k]
        return self.pop[idx].copy(), self.fit[idx].copy()

    def receive_migrants(self, mig_x: np.ndarray, mig_f: np.ndarray):
        k = min(len(mig_x), self.size)
        worst = np.argsort(self.fit)[-k:]
        self.pop[worst] = mig_x[:k]
        self.fit[worst] = mig_f[:k]


class PSOIsland:
    """Остров 2: метод роя частиц (PSO) с линейным убыванием инерции и ограничением скорости."""

    name = "pso"

    def __init__(self, B: Budget, rng: np.random.Generator, size: int, p: dict):
        self.B = B
        self.rng = rng
        self.size = size
        self.w_start = float(p["pso_w_start"])
        self.w_end = float(p["pso_w_end"])
        self.c1 = float(p["pso_c1"])
        self.c2 = float(p["pso_c2"])
        self.vmax = float(p["pso_vmax_frac"]) * B.span

        self.pop = rng.uniform(B.lo, B.hi, size=(size, B.dim))
        self.vel = rng.uniform(-self.vmax * 0.5, self.vmax * 0.5, size=(size, B.dim))
        self.fit = np.full(size, np.inf)
        for i in range(size):
            if B.left <= 0:
                break
            self.fit[i] = B.eval(self.pop[i])

        self.pbest = self.pop.copy()
        self.pbest_f = self.fit.copy()
        g_idx = int(np.argmin(self.pbest_f))
        self.gbest = self.pbest[g_idx].copy()
        self.gbest_f = float(self.pbest_f[g_idx])

    def step(self):
        B = self.B
        if B.left <= 0:
            return
        w = self.w_start + (self.w_end - self.w_start) * B.progress
        r1 = self.rng.random((self.size, B.dim))
        r2 = self.rng.random((self.size, B.dim))

        self.vel = (
            w * self.vel
            + self.c1 * r1 * (self.pbest - self.pop)
            + self.c2 * r2 * (self.gbest - self.pop)
        )
        self.vel = np.clip(self.vel, -self.vmax, self.vmax)

        for i in range(self.size):
            if B.left <= 0:
                break
            raw = self.pop[i] + self.vel[i]
            out_of_bounds = (raw < B.lo) | (raw > B.hi)
            if np.any(out_of_bounds):
                self.vel[i, out_of_bounds] *= -0.5
            x_new = B.reflect(raw)
            f_new = B.eval(x_new)
            self.pop[i] = x_new
            self.fit[i] = f_new
            if f_new < self.pbest_f[i]:
                self.pbest[i] = x_new.copy()
                self.pbest_f[i] = f_new
                if f_new < self.gbest_f:
                    self.gbest = x_new.copy()
                    self.gbest_f = f_new

    def best_migrants(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        idx = np.argsort(self.pbest_f)[:k]
        return self.pbest[idx].copy(), self.pbest_f[idx].copy()

    def receive_migrants(self, mig_x: np.ndarray, mig_f: np.ndarray):
        """Мигрант становится частицей с нулевой скоростью и pbest = x (заменяет худших)."""
        k = min(len(mig_x), self.size)
        worst = np.argsort(self.pbest_f)[-k:]
        self.pop[worst] = mig_x[:k]
        self.fit[worst] = mig_f[:k]
        self.vel[worst] = 0.0
        self.pbest[worst] = mig_x[:k]
        self.pbest_f[worst] = mig_f[:k]
        g_idx = int(np.argmin(self.pbest_f))
        if self.pbest_f[g_idx] < self.gbest_f:
            self.gbest = self.pbest[g_idx].copy()
            self.gbest_f = float(self.pbest_f[g_idx])


class DEIsland:
    """Остров 3: дифференциальная эволюция (стратегия DE/rand/1/bin)."""

    name = "de"

    def __init__(self, B: Budget, rng: np.random.Generator, size: int, p: dict):
        self.B = B
        self.rng = rng
        self.size = size
        self.F = float(p["de_F"])
        self.CR = float(p["de_CR"])

        self.pop = rng.uniform(B.lo, B.hi, size=(size, B.dim))
        self.fit = np.full(size, np.inf)
        for i in range(size):
            if B.left <= 0:
                break
            self.fit[i] = B.eval(self.pop[i])

    def step(self):
        B = self.B
        if B.left <= 0 or self.size < 4:
            return
        dim = B.dim
        new_pop = self.pop.copy()
        new_fit = self.fit.copy()

        for i in range(self.size):
            if B.left <= 0:
                break
            # Выбор трёх различных индексов r1, r2, r3 != i
            r1 = int(self.rng.integers(0, self.size - 1))
            if r1 >= i:
                r1 += 1
            r2 = int(self.rng.integers(0, self.size - 2))
            for ex in sorted((i, r1)):
                if r2 >= ex:
                    r2 += 1
            r3 = int(self.rng.integers(0, self.size - 3))
            for ex in sorted((i, r1, r2)):
                if r3 >= ex:
                    r3 += 1

            # Мутация rand/1
            v = self.pop[r1] + self.F * (self.pop[r2] - self.pop[r3])
            v = B.reflect(v)

            # Биномиальное скрещивание с обязательной координатой j_rand
            u = self.pop[i].copy()
            j_rand = int(self.rng.integers(0, dim))
            cross = self.rng.random(dim) < self.CR
            cross[j_rand] = True
            u[cross] = v[cross]

            f_u = B.eval(u)
            if f_u <= self.fit[i]:
                new_pop[i] = u
                new_fit[i] = f_u

        self.pop = new_pop
        self.fit = new_fit

    def best_migrants(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        idx = np.argsort(self.fit)[:k]
        return self.pop[idx].copy(), self.fit[idx].copy()

    def receive_migrants(self, mig_x: np.ndarray, mig_f: np.ndarray):
        """Мигранты заменяют худших особей и сразу участвуют в разностных векторах."""
        k = min(len(mig_x), self.size)
        worst = np.argsort(self.fit)[-k:]
        self.pop[worst] = mig_x[:k]
        self.fit[worst] = mig_f[:k]


ISLAND_CLASSES = {
    "ga": GAIsland,
    "pso": PSOIsland,
    "de": DEIsland,
}


def _collect_points(islands) -> np.ndarray:
    return np.vstack([isl.pop for isl in islands])


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)

    active = tuple(p["active_islands"])
    pop_size = int(p["pop_per_island"])
    mig_interval = int(p["migration_interval"])
    mig_count = int(p["migration_count"])

    islands = [ISLAND_CLASSES[name](B, rng, pop_size, p) for name in active]
    B.snap("старт", _collect_points(islands))

    gen = 0
    mig_num = 0
    mid_snapped = False
    first_mig_snapped = False

    while B.left > 0:
        gen += 1
        # Последовательное моделирование островов (один поток вычислений)
        for isl in islands:
            if B.left <= 0:
                break
            isl.step()

        # Кольцевая миграция ГА -> PSO -> DE -> ГА каждые k поколений
        if len(islands) > 1 and mig_interval > 0 and mig_count > 0 and gen % mig_interval == 0:
            mig_num += 1
            B.stage(f"миграция {mig_num}")
            packets = [isl.best_migrants(mig_count) for isl in islands]
            for idx, target in enumerate(islands):
                src_idx = (idx - 1) % len(islands)
                target.receive_migrants(*packets[src_idx])
            if not first_mig_snapped:
                B.snap(f"миграция {mig_num}", _collect_points(islands))
                first_mig_snapped = True

        if not mid_snapped and B.nfe >= max_nfe // 2:
            B.snap("середина", _collect_points(islands))
            mid_snapped = True

    B.snap("финал", _collect_points(islands))
    return B.result()
