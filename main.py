import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import threading
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse import diags

# Физические константы и параметры
class MaterialParams:
    def __init__(self):
        # Геометрия
        self.L = 0.5                    # м
        self.W = 0.3                    # м
        
        # Свойства преформы
        self.porosity = 0.55
        self.permeability = 2e-9        # м²
        
        # Свойства смолы
        self.mu_ref = 0.35              # Па·с (вязкость при T_ref)
        self.T_ref = 325.0              # K (температура, при которой измерена mu_ref)
        self.Ea_R = 4500.0              # K (энергия активации вязкости)
        self.rho = 1150.0               # кг/м³
        self.cp = 1600.0                # Дж/(кг·К)
        self.k_eff = 3                  # Вт/(м·К)
        
        # Кинетика отверждения
        self.K0 = 3e5                   # 1/с
        self.Ea_R_kin = 6200.0          # K (энергия активации реакции)
        self.Hr = 100e3                 # Дж/кг
        self.alpha_crit = 0.9
        
        # Граничные условия
        self.P_inlet = 101325.0         # Па
        self.P_vacuum = 15000.0         # Па
        self.T_inlet = 328.0            # K
        self.T_ambient = 298.0          # K
        self.h_conv = 200.0             # Вт/(м²·К)
        
        # Время симуляции
        self.total_time = 1200.0        # с
        self.dt = 0.1                   # с

# Сетка и дискретизация
class Grid2D:
    def __init__(self, L, W, nx=30, ny=20):
        self.nx = nx
        self.ny = ny
        self.L = L
        self.W = W
        self.dx = L / nx
        self.dy = W / ny
        
        # Центры ячеек
        self.x_centers = np.linspace(self.dx/2, L - self.dx/2, nx)
        self.y_centers = np.linspace(self.dy/2, W - self.dy/2, ny)
        self.X, self.Y = np.meshgrid(self.x_centers, self.y_centers, indexing='ij')
        
        # Статусы: 0=сухая, 1=заполняемая, 2=мокрая
        self.status = np.zeros((nx, ny), dtype=int)
        self.fill_fraction = np.zeros((nx, ny))
        
        # Списки входных и вакуумных ячеек
        self.inlet_cells = []
        self.vacuum_cells = []
        
    def set_inlets(self, inlet_list):
        self.inlet_cells = inlet_list
        for i, j in inlet_list:
            self.status[i, j] = 2
            self.fill_fraction[i, j] = 1.0
            
    def set_vacuums(self, vacuum_list):
        self.vacuum_cells = vacuum_list
        
    def get_neighbors(self, i, j):
        neighbors = []
        if i > 0: neighbors.append((i-1, j))
        if i < self.nx-1: neighbors.append((i+1, j))
        if j > 0: neighbors.append((i, j-1))
        if j < self.ny-1: neighbors.append((i, j+1))
        return neighbors

# Решатель физики
class PhysicsSolver:
    def __init__(self, params, grid):
        self.p = params
        self.g = grid
        self.flag = True
        
        self.P = np.ones((grid.nx, grid.ny)) * self.p.P_vacuum
        self.T = np.ones((grid.nx, grid.ny)) * self.p.T_inlet
        self.alpha = np.zeros((grid.nx, grid.ny))
        self.mu = np.ones((grid.nx, grid.ny)) * self.p.mu_ref
        self.vx = np.zeros((grid.nx, grid.ny))
        self.vy = np.zeros((grid.nx, grid.ny))
        
        # Граничные условия на входах
        for i, j in self.g.inlet_cells:
            self.P[i, j] = self.p.P_inlet
            self.T[i, j] = self.p.T_inlet
        for i, j in self.g.vacuum_cells:
            self.P[i, j] = self.p.P_vacuum

        # Вспомогательные массивы для итераций (SOR)
        self.pressure_tol = 1e-6
        self.pressure_max_iter = 500
        self.omega_sor = 1.5

    # ------------------------------------------------------------------
    # 1. Вычисление вязкости (зависимость от T и alpha)
    # ------------------------------------------------------------------      
    def compute_viscosity(self):
        alpha_crit = self.p.alpha_crit
        alpha_clipped = np.clip(self.alpha, 0.0, alpha_crit * 0.99)
        f_alpha = (self.p.alpha_crit / (self.p.alpha_crit - alpha_clipped + 1e-6)) ** 1.5
        temp_factor = np.exp(self.p.Ea_R * (1.0/self.T - 1.0/self.p.T_ref))

        self.mu = self.p.mu_ref * temp_factor * f_alpha
        max_mu = 1e5
        min_mu = 0.1
        self.mu = np.clip(self.mu, min_mu, max_mu)

        # Сухие ячейки получают максимальную вязкость
        dry = (self.g.status == 0)
        self.mu[dry] = max_mu

    # ------------------------------------------------------------------
    # 2. Решение уравнения давления (МКО, 5-точечный шаблон)
    # ------------------------------------------------------------------
    def solve_pressure(self, max_iter=None, tol=None):
        if max_iter is None:
            max_iter = self.pressure_max_iter
        if tol is None:
            tol = self.pressure_tol

        nx, ny = self.g.nx, self.g.ny
        dx, dy = self.g.dx, self.g.dy
        K = self.p.permeability
        active = (self.g.status > 0)

        N = nx * ny
        A = lil_matrix((N, N))
        b = np.zeros(N)

        for i in range(nx):
            for j in range(ny):
                k = i + j * nx
                is_inlet = (i, j) in self.g.inlet_cells
                is_vac   = (i, j) in self.g.vacuum_cells

                if is_inlet or is_vac:
                    A[k, k] = 1.0
                    b[k] = self.p.P_inlet if is_inlet else self.p.P_vacuum
                    continue
                if not active[i, j]:
                    A[k, k] = 1.0
                    b[k] = self.p.P_vacuum
                    continue

                A_E = 0.0; A_W = 0.0; A_N = 0.0; A_S = 0.0

                if i < nx-1:
                    if active[i+1, j]:
                        mu_face = 2.0 * self.mu[i,j] * self.mu[i+1,j] / (self.mu[i,j] + self.mu[i+1,j] + 1e-12)
                        A_E = (K / mu_face) * (dy / dx)
                    else:
                        mu_face = self.mu[i,j]
                        A_E = (K / mu_face) * (dy / dx)
                        b[k] += A_E * self.p.P_vacuum

                if i > 0:
                    if active[i-1, j]:
                        mu_face = 2.0 * self.mu[i,j] * self.mu[i-1,j] / (self.mu[i,j] + self.mu[i-1,j] + 1e-12)
                        A_W = (K / mu_face) * (dy / dx)
                    else:
                        mu_face = self.mu[i,j]
                        A_W = (K / mu_face) * (dy / dx)
                        b[k] += A_W * self.p.P_vacuum

                if j < ny-1:
                    if active[i, j+1]:
                        mu_face = 2.0 * self.mu[i,j] * self.mu[i,j+1] / (self.mu[i,j] + self.mu[i,j+1] + 1e-12)
                        A_N = (K / mu_face) * (dx / dy)
                    else:
                        mu_face = self.mu[i,j]
                        A_N = (K / mu_face) * (dx / dy)
                        b[k] += A_N * self.p.P_vacuum

                if j > 0:
                    if active[i, j-1]:
                        mu_face = 2.0 * self.mu[i,j] * self.mu[i,j-1] / (self.mu[i,j] + self.mu[i,j-1] + 1e-12)
                        A_S = (K / mu_face) * (dx / dy)
                    else:
                        mu_face = self.mu[i,j]
                        A_S = (K / mu_face) * (dx / dy)
                        b[k] += A_S * self.p.P_vacuum

                A_P = A_E + A_W + A_N + A_S

                if A_P == 0.0:
                    A[k, k] = 1.0
                    b[k] = self.p.P_vacuum
                else:
                    A[k, k] = A_P
                    if A_E > 0 and active[i+1, j]:
                        A[k, i+1 + j*nx] = -A_E
                    if A_W > 0 and active[i-1, j]:
                        A[k, i-1 + j*nx] = -A_W
                    if A_N > 0 and active[i, j+1]:
                        A[k, i + (j+1)*nx] = -A_N
                    if A_S > 0 and active[i, j-1]:
                        A[k, i + (j-1)*nx] = -A_S

        # Решение линейной системы
        A_csr = A.tocsr()
        eps = 1e-12
        A_csr = A_csr + diags([eps], [0], shape=(N, N))
        P_new = spsolve(A_csr, b)
        self.P = P_new.reshape((nx, ny), order='F')

        for i, j in self.g.inlet_cells:
            self.P[i, j] = self.p.P_inlet
        for i, j in self.g.vacuum_cells:
            self.P[i, j] = self.p.P_vacuum
        
    # ------------------------------------------------------------------
    # 3. Вычисление скорости Дарси (на гранях)
    # ------------------------------------------------------------------
    def compute_velocity(self):
        nx, ny = self.g.nx, self.g.ny
        dx, dy = self.g.dx, self.g.dy
        K = self.p.permeability

        u_face = np.zeros((nx + 1, ny))
        v_face = np.zeros((nx, ny + 1))

        for i in range(nx - 1):
            for j in range(ny):
                if self.g.status[i, j] > 0 or self.g.status[i + 1, j] > 0:
                    P_left = self.P[i, j]
                    P_right = self.P[i + 1, j]

                    if self.g.status[i, j] > 0 and self.g.status[i + 1, j] > 0:
                        mu_face = 2.0 * self.mu[i, j] * self.mu[i + 1, j] / (self.mu[i, j] + self.mu[i + 1, j] + 1e-12)
                    elif self.g.status[i, j] > 0:
                        mu_face = self.mu[i, j]
                    else:
                        mu_face = self.mu[i + 1, j]

                    u_face[i + 1, j] = -(K / mu_face) * (P_right - P_left) / dx

        for i in range(nx):
            for j in range(ny - 1):
                if self.g.status[i, j] > 0 or self.g.status[i, j + 1] > 0:
                    P_bottom = self.P[i, j]
                    P_top = self.P[i, j + 1]

                    if self.g.status[i, j] > 0 and self.g.status[i, j + 1] > 0:
                        mu_face = 2.0 * self.mu[i, j] * self.mu[i, j + 1] / (self.mu[i, j] + self.mu[i, j + 1] + 1e-12)
                    elif self.g.status[i, j] > 0:
                        mu_face = self.mu[i, j]
                    else:
                        mu_face = self.mu[i, j + 1]

                    v_face[i, j + 1] = -(K / mu_face) * (P_top - P_bottom) / dy

        self.vx = np.zeros((nx, ny))
        self.vy = np.zeros((nx, ny))
        for i in range(nx):
            for j in range(ny):
                u_left = u_face[i, j] if i > 0 else 0.0
                u_right = u_face[i + 1, j] if i < nx - 1 else 0.0
                self.vx[i, j] = 0.5 * (u_left + u_right)

                v_bottom = v_face[i, j] if j > 0 else 0.0
                v_top = v_face[i, j + 1] if j < ny - 1 else 0.0
                self.vy[i, j] = 0.5 * (v_bottom + v_top)

    # ------------------------------------------------------------------
    # 4. Решение уравнения энергии (неявная схема, МКО)
    # ------------------------------------------------------------------
    def solve_temperature(self, dt, max_iter=20, tol=1e-4):
        nx, ny = self.g.nx, self.g.ny
        dx, dy = self.g.dx, self.g.dy
        rho = self.p.rho
        cp = self.p.cp
        k_eff = self.p.k_eff
        Hr = self.p.Hr

        active = (self.g.status > 0)
        N = nx * ny
        T_old = self.T.copy()

        for _ in range(max_iter):
            A = lil_matrix((N, N))
            b = np.zeros(N)

            for i in range(nx):
                for j in range(ny):
                    k = i + j * nx
                    if not active[i, j]:
                        A[k, k] = 1.0
                        b[k] = self.p.T_ambient
                        continue

                    # Диффузионные проводимости
                    D_e = k_eff * dy / dx
                    D_w = k_eff * dy / dx
                    D_n = k_eff * dx / dy
                    D_s = k_eff * dx / dy

                    # Нестационарный член
                    a_P0 = rho * cp * dx * dy / dt

                    # Источник от реакции
                    dalpha_dt = self.compute_dalpha_dt(i, j)
                    Q_reaction = rho * Hr * dalpha_dt * dx * dy

                    a_E = D_e
                    a_W = D_w
                    a_N = D_n
                    a_S = D_s
                    a_P = a_E + a_W + a_N + a_S + a_P0

                    A[k, k] = a_P
                    if i < nx-1 and active[i+1, j]:
                        A[k, i+1 + j*nx] = -a_E
                    if i > 0 and active[i-1, j]:
                        A[k, i-1 + j*nx] = -a_W
                    if j < ny-1 and active[i, j+1]:
                        A[k, i + (j+1)*nx] = -a_N
                    if j > 0 and active[i, j-1]:
                        A[k, i + (j-1)*nx] = -a_S

                    b[k] = a_P0 * T_old[i, j] + Q_reaction

                    if (i, j) in self.g.inlet_cells:
                        A[k, :] = 0
                        A[k, k] = 1.0
                        b[k] = self.p.T_inlet
                    elif i == 0 or i == nx-1 or j == 0 or j == ny-1:
                        h = self.p.h_conv
                        T_amb = self.p.T_ambient
                        perimeter = 0.0
                        if i == 0 or i == nx-1:
                            perimeter += dy
                        if j == 0 or j == ny-1:
                            perimeter += dx
                        A[k, k] += h * perimeter
                        b[k] += h * perimeter * T_amb

            A_csr = A.tocsr()
            T_new_flat = spsolve(A_csr, b)
            T_new = T_new_flat.reshape((nx, ny), order='F')
            T_new = np.clip(T_new, 273.0, T_old + 2.0)   # ограничение сверху
            self.T = T_new.copy()

            for i, j in self.g.inlet_cells:
                self.T[i, j] = self.p.T_inlet

            diff = np.linalg.norm(self.T - T_old) / (np.linalg.norm(T_old) + 1e-12)
            if diff < tol:
                break
            T_old = self.T.copy()

    # ------------------------------------------------------------------
    # 5. Скорость отверждения (правая часть ОДУ для alpha)
    # ------------------------------------------------------------------
    def compute_dalpha_dt(self, i, j):
        T = self.T[i, j]
        alpha = self.alpha[i, j]
        if alpha >= self.p.alpha_crit * 0.999 or T <= 0 or T > 600:
            return 0.0
        base = 1.0 - alpha / self.p.alpha_crit
        if base <= 0:
            return 0.0
        return self.p.K0 * np.exp(-self.p.Ea_R_kin / T) * (base) ** 1.5

    # ------------------------------------------------------------------
    # 6. Обновление степени отверждения (интегрирование ОДУ)
    # ------------------------------------------------------------------
    def update_cure(self, dt):
        nx, ny = self.g.nx, self.g.ny
        for i in range(nx):
            for j in range(ny):
                if self.g.status[i, j] == 0:
                    continue
                T = self.T[i, j]
                a0 = self.alpha[i, j]
                if a0 >= self.p.alpha_crit * 0.999:
                    continue

                def rhs(a):
                    if a >= self.p.alpha_crit * 0.999:
                        return 0.0
                    base = 1.0 - a / self.p.alpha_crit
                    if base < 0:
                        base = 0.0
                    return self.p.K0 * np.exp(-self.p.Ea_R_kin / T) * (base) ** 1.5

                try:
                    k1 = rhs(a0)
                    k2 = rhs(a0 + 0.5*dt*k1)
                    k3 = rhs(a0 + 0.5*dt*k2)
                    k4 = rhs(a0 + dt*k3)
                    a_new = a0 + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
                except:
                    a_new = a0
                a_new = min(a_new, self.p.alpha_crit * 0.999)
                a_new = max(a_new, 0.0)
                self.alpha[i, j] = a_new

    # ------------------------------------------------------------------
    # 7. Продвижение фронта пропитки (метод VOF на основе потоков)
    # ------------------------------------------------------------------
    def advance_front(self, dt):
        nx, ny = self.g.nx, self.g.ny
        dx, dy = self.g.dx, self.g.dy
        phi = self.p.porosity
        V_cell = dx * dy * phi

        F = self.g.fill_fraction.copy()
        status = self.g.status.copy()

        for i, j in self.g.inlet_cells:
            F[i, j] = 1.0
            status[i, j] = 2

        for i, j in self.g.vacuum_cells:
            F[i, j] = 0.0
            if status[i, j] == 0:
                status[i, j] = 2

        for i in range(nx):
            for j in range(ny):
                if status[i, j] != 2:
                    continue
                for ni, nj in self.g.get_neighbors(i, j):
                    if status[ni, nj] == 2:
                        continue

                    if ni == i+1 and nj == j:
                        u = 0.5 * (self.vx[i, j] + self.vx[i+1, j])
                        Q = u * dy * 1.0
                    elif ni == i-1 and nj == j:
                        u = 0.5 * (self.vx[i-1, j] + self.vx[i, j])
                        Q = -u * dy * 1.0
                    elif ni == i and nj == j+1:
                        v = 0.5 * (self.vy[i, j] + self.vy[i, j+1])
                        Q = v * dx * 1.0
                    elif ni == i and nj == j-1:
                        v = 0.5 * (self.vy[i, j-1] + self.vy[i, j])
                        Q = -v * dx * 1.0
                    else:
                        continue

                    if Q <= 0:
                        continue

                    V_transfer = Q * dt
                    V_need = (1.0 - F[ni, nj]) * V_cell
                    V_actual = min(V_transfer, V_need)

                    if V_actual <= 0:
                        continue

                    F[ni, nj] += V_actual / V_cell
                    if status[ni, nj] == 0:
                        status[ni, nj] = 1
                    if F[ni, nj] >= 0.999:
                        status[ni, nj] = 2

        self.g.fill_fraction = np.clip(F, 0.0, 1.0)
        self.g.status = status

    # ------------------------------------------------------------------
    # 8. Один шаг по времени с внутренними итерациями
    # ------------------------------------------------------------------
    def time_step(self, dt):
        self.compute_viscosity()
        self.solve_pressure()
        self.compute_velocity()
        self.solve_temperature(dt)
        self.update_cure(dt)
        self.advance_front(dt)

# Калькулятор состояний
class SimulationStates:
    def __init__(self, params, grid, progress_callback=None):
        self.params = params
        self.grid = grid
        self.progress_callback = progress_callback
        
        self.solver = PhysicsSolver(params, grid)
        self.time_points = []
        self.states = []
        
    def run(self):
        t = 0.0
        step = 0
        total_steps = int(self.params.total_time / self.params.dt) + 1
        
        self.save_state(t)
        
        while t < self.params.total_time:
            dt = min(self.params.dt, self.params.total_time - t)
            self.solver.time_step(dt)
            t += dt
            step += 1
            self.save_state(t)

            st = self.states[-1]
            P_max = np.max(self.solver.P) if np.any(self.grid.status > 0) else 0.0
            v_abs = np.sqrt(self.solver.vx**2 + self.solver.vy**2)
            v_max = np.max(v_abs) if np.any(self.grid.status > 0) else 0.0
            if self.progress_callback:
                self.progress_callback(step / total_steps)
                
        print(f"Расчёт завершён. Сохранено {len(self.states)} состояний.")
        
    def save_state(self, t):
        fill_frac = self.grid.fill_fraction
        status = self.grid.status
        T = self.solver.T
        alpha = self.solver.alpha
        mu = self.solver.mu
        
        total_cells = self.grid.nx * self.grid.ny
        fill_percent = np.sum(fill_frac) / total_cells * 100
        if np.any(status > 0):
            T_max = np.max(T[status > 0])
            avg_alpha = np.mean(alpha[status > 0])
            avg_mu = np.mean(mu[status > 0])
        else:
            T_max = self.params.T_inlet
            avg_alpha = 0.0
            avg_mu = self.params.mu0
        
        state = {
            'time': t,
            'fill_fraction': fill_frac.copy(),
            'status': status.copy(),
            'T': T.copy(),
            'alpha': alpha.copy(),
            'P': self.solver.P.copy(),
            'mu': mu.copy(),
            'vx': self.solver.vx.copy(),
            'vy': self.solver.vy.copy(),
            'fill_percent': fill_percent,
            'T_max': T_max,
            'avg_alpha': avg_alpha,
            'avg_mu': avg_mu
        }
        self.states.append(state)
        self.time_points.append(t)

# GUI приложение
class VacuumInfusionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Симуляция вакуумной инфузии")
        self.root.geometry("1200x700")
        
        self.params = MaterialParams()
        self.grid = Grid2D(self.params.L, self.params.W, nx=30, ny=20)
        
        # Входы смолы
        inlet_list = [(self.grid.nx//2, j) for j in range(self.grid.ny//2-2, self.grid.ny//2+3)]
        vacuum_list = [(self.grid.nx-1, j) for j in range(self.grid.ny//2-2, self.grid.ny//2+3)]
        self.grid.set_inlets(inlet_list)
        self.grid.set_vacuums(vacuum_list)
        
        self.sim_states = None
        self.calculation_done = False
        self.progress_var = tk.DoubleVar(value=0.0)
        
        self.left_frame = tk.Frame(root, width=int(root.winfo_screenwidth() * 0.7))
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.right_frame = tk.Frame(root, width=int(root.winfo_screenwidth() * 0.3))
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.init_3d_view()
        self.init_info_panel()
        
        self.time_var = tk.DoubleVar(value=0.0)
        self.time_var.trace_add("write", self.on_time_var_changed)
        self.init_time_controls()
        
        self.start_calculation()
        
    def start_calculation(self):
        self.progress_bar = ttk.Progressbar(self.right_frame, variable=self.progress_var, maximum=1.0)
        self.progress_bar.pack(fill=tk.X, padx=10, pady=5)
        self.status_label = tk.Label(self.right_frame, text="Расчёт состояний...", font=("Arial", 10))
        self.status_label.pack()
        
        def progress_callback(frac):
            self.progress_var.set(frac)
            self.root.update_idletasks()
            
        def run_calculation():
            self.sim_states = SimulationStates(self.params, self.grid, progress_callback)
            self.sim_states.run()
            self.calculation_done = True
            self.root.after(0, self.on_calculation_finished)
            
        threading.Thread(target=run_calculation, daemon=True).start()
        
    def on_calculation_finished(self):
        self.status_label.config(text="Расчёт завершён")
        self.progress_bar.pack_forget()
        self.slider.config(state=tk.NORMAL, to=self.params.total_time)
        self.play_button.config(state=tk.NORMAL)
        self.time_var.set(0.0)
        self.slider.set(0.0)
        self.update_view_from_time(0.0)
        
    def init_3d_view(self):
        self.fig = plt.Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel('X (м)')
        self.ax.set_ylabel('Y (м)')
        self.ax.set_title('Фронт пропитки')
        self.ax.set_aspect('equal')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.left_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.left_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
    def init_info_panel(self):
        title = tk.Label(self.right_frame, text="Параметры модели", font=("Arial", 14, "bold"))
        title.pack(pady=10)

        scroll_frame = tk.Frame(self.right_frame)
        scroll_frame.pack(fill="x", padx=5, pady=5)

        canvas = tk.Canvas(scroll_frame, borderwidth=0, highlightthickness=0, height=200)
        scrollbar = tk.Scrollbar(scroll_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Блок начальных параметров
        param_frame = tk.LabelFrame(scrollable_frame, text="Начальные параметры", font=("Arial", 11, "bold"))
        param_frame.pack(fill="x", padx=5, pady=5)

        params_text = (
            f"Длина преформы: {self.params.L} м\n"
            f"Ширина преформы: {self.params.W} м\n"
            f"Пористость: {self.params.porosity}\n"
            f"Проницаемость: {self.params.permeability:.1e} м²\n"
            f"Вязкость (опорная): {self.params.mu_ref} Па·с\n"
            f"Опорная температура: {self.params.T_ref} K\n"
            f"Энергия активации вязкости: {self.params.Ea_R} K\n"
            f"Плотность смолы: {self.params.rho} кг/м³\n"
            f"Теплоёмкость смолы: {self.params.cp} Дж/(кг·К)\n"
            f"Теплопроводность композита: {self.params.k_eff} Вт/(м·К)\n"
            f"Константа скорости реакции (K0): {self.params.K0:.1e} 1/с\n"
            f"Энергия активации реакции: {self.params.Ea_R_kin} K\n"
            f"Теплота реакции: {self.params.Hr/1000:.0f} кДж/кг\n"
            f"Критическая степень отверждения: {self.params.alpha_crit}\n"
            f"Давление на входе: {self.params.P_inlet/1000:.1f} кПа\n"
            f"Давление вакуума: {self.params.P_vacuum/1000:.1f} кПа\n"
            f"Температура входа: {self.params.T_inlet} K\n"
            f"Температура среды: {self.params.T_ambient} K\n"
            f"Коэф. теплоотдачи: {self.params.h_conv} Вт/(м²·К)\n"
            f"Общее время симуляции: {self.params.total_time} с\n"
            f"Шаг по времени: {self.params.dt} с"
        )
        tk.Label(param_frame, text=params_text, font=("Arial", 9), justify=tk.LEFT).pack(anchor="w", padx=5, pady=2)
        ttk.Separator(self.right_frame, orient='horizontal').pack(fill='x', padx=10, pady=5)

        # Блок текущего состояния
        self.state_frame = tk.LabelFrame(self.right_frame, text="Текущее состояние", font=("Arial", 11, "bold"))
        self.state_frame.pack(fill="x", padx=10, pady=5)
        self.fill_label = tk.Label(self.state_frame, text="Заполнение: 0.0%", font=("Arial", 10), anchor='w')
        self.fill_label.pack(fill="x", padx=5, pady=1)
        self.pressure_label = tk.Label(self.state_frame, text="Макс. давление: 0 Па", font=("Arial", 10), anchor='w')
        self.pressure_label.pack(fill="x", padx=5, pady=1)
        self.velocity_label = tk.Label(self.state_frame, text="Макс. скорость: 0.000 м/с", font=("Arial", 10), anchor='w')
        self.velocity_label.pack(fill="x", padx=5, pady=1)
        self.temp_label = tk.Label(self.state_frame, text="Макс. температура: 293.2 K", font=("Arial", 10), anchor='w')
        self.temp_label.pack(fill="x", padx=5, pady=1)
        self.alpha_label = tk.Label(self.state_frame, text="Средняя α: 0.000", font=("Arial", 10), anchor='w')
        self.alpha_label.pack(fill="x", padx=5, pady=1)
        self.mu_label = tk.Label(self.state_frame, text="Средняя вязкость: 0.35 Па·с", font=("Arial", 10), anchor='w')
        self.mu_label.pack(fill="x", padx=5, pady=1)
        self.mu_max_label = tk.Label(self.state_frame, text="Макс. вязкость: 0.35 Па·с", font=("Arial", 10), anchor='w')
        self.mu_max_label.pack(fill="x", padx=5, pady=1)
        self.time_label = tk.Label(self.right_frame, text="Время: 0.0 с", font=("Arial", 14, "bold"))
        self.time_label.pack(pady=5)
        
    def init_time_controls(self):
        control_frame = tk.Frame(self.right_frame)
        control_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=20)
        
        top_row = tk.Frame(control_frame)
        top_row.pack(fill=tk.X)
        tk.Label(top_row, text="Время процесса:", font=("Arial", 10)).pack(side=tk.LEFT)
        
        self.play_button = tk.Button(top_row, text="▶", font=("Arial", 12), width=3,
                                     command=self.toggle_play_pause, state=tk.DISABLED)
        self.play_button.pack(side=tk.RIGHT)
        
        self.slider = tk.Scale(
            control_frame, from_=0.0, to=self.params.total_time,
            orient=tk.HORIZONTAL, variable=self.time_var,
            resolution=0.1, length=300, command=self.on_slider_move,
            state=tk.DISABLED
        )
        self.slider.pack(fill=tk.X, pady=5)
        
        time_limits = tk.Frame(control_frame)
        time_limits.pack(fill=tk.X)
        tk.Label(time_limits, text="0 с").pack(side=tk.LEFT)
        tk.Label(time_limits, text=f"{self.params.total_time} с").pack(side=tk.RIGHT)
        
        self.playing = False
        self.animation_id = None
        
    def toggle_play_pause(self):
        if not self.calculation_done:
            return
        if self.playing:
            self.stop_animation()
        else:
            self.start_animation()
            
    def start_animation(self):
        self.playing = True
        self.play_button.config(text="⏸")
        self.animate_step()
        
    def stop_animation(self):
        self.playing = False
        self.play_button.config(text="▶")
        if self.animation_id:
            self.root.after_cancel(self.animation_id)
            self.animation_id = None
            
    def animate_step(self):
        if not self.playing:
            return
        current_t = self.time_var.get()
        next_t = None
        for t in self.sim_states.time_points:
            if t > current_t + 0.01:
                next_t = t
                break
        if next_t is not None:
            self.time_var.set(next_t)
            self.slider.set(next_t)
            self.update_view_from_time(next_t)
            self.animation_id = self.root.after(100, self.animate_step)
        else:
            self.stop_animation()
            
    def on_slider_move(self, value):
        t = float(value)
        self.update_view_from_time(t)
        
    def on_time_var_changed(self, *args):
        pass
        
    def update_view_from_time(self, t):
        if not self.calculation_done:
            return
        times = self.sim_states.time_points
        idx = np.argmin(np.abs(np.array(times) - t))
        state = self.sim_states.states[idx]

        self.time_label.config(text=f"Время: {times[idx]:.2f} с")

        self.fill_label.config(text=f"Заполнение: {state['fill_percent']:.1f}%")
        self.temp_label.config(text=f"Макс. температура: {state['T_max']:.1f} K")
        self.alpha_label.config(text=f"Средняя α: {state['avg_alpha']:.3f}")

        P = state['P']
        mu = state['mu']
        vx = state['vx']
        vy = state['vy']
        status = state['status']

        active = (status > 0)
        if np.any(active):
            p_max = np.max(P[active])
            v_abs = np.sqrt(vx**2 + vy**2)
            v_max = np.max(v_abs[active])
            mu_avg = np.mean(mu[active])
            mu_max = np.max(mu[active])
        else:
            p_max = 0.0
            v_max = 0.0
            mu_avg = self.params.mu_ref
            mu_max = self.params.mu_ref

        self.pressure_label.config(text=f"Макс. давление: {p_max:.1f} Па")
        self.velocity_label.config(text=f"Макс. скорость: {v_max:.3e} м/с")
        self.mu_label.config(text=f"Средняя вязкость: {mu_avg:.2f} Па·с")
        self.mu_max_label.config(text=f"Макс. вязкость: {mu_max:.2f} Па·с")

        self.draw_state(state)
        
    def draw_state(self, state): 
        self.ax.clear()
        self.ax.set_xlabel('X (м)')
        self.ax.set_ylabel('Y (м)')
        self.ax.set_title(f"Время: {state['time']:.1f} с")
        self.ax.set_aspect('equal')
        
        fill = state['fill_fraction'].T
        im = self.ax.imshow(fill, extent=[0, self.params.L, 0, self.params.W],
                            origin='lower', cmap='Blues', vmin=0, vmax=1, alpha=0.8)
        
        if np.any(state['status'] == 2):
            self.ax.contour(state['status'].T, levels=[1.5], colors='red', linewidths=2,
                            extent=[0, self.params.L, 0, self.params.W])
        
        for i, j in self.grid.inlet_cells:
            x = (i + 0.5) * self.grid.dx
            y = (j + 0.5) * self.grid.dy
            self.ax.plot(x, y, 'go', markersize=8, label='Вход' if (i,j)==self.grid.inlet_cells[0] else "")
        for i, j in self.grid.vacuum_cells:
            x = (i + 0.5) * self.grid.dx
            y = (j + 0.5) * self.grid.dy
            self.ax.plot(x, y, 'bs', markersize=8, label='Вакуум' if (i,j)==self.grid.vacuum_cells[0] else "")
        
        handles, labels = self.ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        self.ax.legend(by_label.values(), by_label.keys())
        self.canvas.draw()

    def run(self):
        self.root.mainloop() 


if __name__ == "__main__":
    root = tk.Tk()
    app = VacuumInfusionApp(root)
    app.run()