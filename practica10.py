import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figuras", exist_ok=True)

HBAR = 1.054571817e-34
M_E = 9.1093837e-31
E_CHARGE = 1.602176634e-19
C_LUZ = 2.99792458e8

def rk4_paso(f, x, y, h, *args):
    """Un paso de Runge-Kutta de cuarto orden para un sistema y' = f(x,y)"""
    k1 = f(x, y, *args)
    k2 = f(x + 0.5 * h, y + 0.5 * h * k1, *args)
    k3 = f(x + 0.5 * h, y + 0.5 * h * k2, *args)
    k4 = f(x + h, y + h * k3, *args)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def biseccion(f, a, b, tol=1e-13, max_iter=200):
    """Raíz de f en [a,b] por bisección, suponiendo cambio de signo"""
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise ValueError("El intervalo no contiene un cambio de signo")
    for _ in range(max_iter):
        c = 0.5 * (a + b)
        fc = f(c)
        if abs(b - a) < tol or abs(fc) < tol:
            return c
        if fa * fc <= 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    return 0.5 * (a + b)


# Ejercicio 1: pozo infinito y potencial escalón
def ejercicio_1():
    """Pozo infinito de 1 nm, escalón y perfil evanescente"""
    a = 1.0e-9
    print("\nEjercicio 1")
    print("Pozo infinito de anchura a = 1.00 nm")

    energias_J = []
    energias_eV = []
    for n in range(1, 4):
        E = n**2 * np.pi**2 * HBAR**2 / (2.0 * M_E * a**2)
        energias_J.append(E)
        energias_eV.append(E / E_CHARGE)
        print(f"E{n} = {E:.6e} J = {E/E_CHARGE:.6f} eV")

    dE21 = energias_J[1] - energias_J[0]
    lam_foton = C_LUZ * 6.62607015e-34 / dE21
    print(f"Delta E(2->1) = {dE21:.6e} J = {dE21/E_CHARGE:.6f} eV")
    print(f"lambda foton  = {lam_foton:.6e} m = {lam_foton*1e9:.3f} nm")

    V0 = 10.0
    E1 = 12.0
    k1 = np.sqrt(2.0 * E1)
    k2 = np.sqrt(2.0 * (E1 - V0))
    R1 = ((k1 - k2) / (k1 + k2))**2
    T1 = 4.0 * k1 * k2 / (k1 + k2)**2
    print(f"\nEscalón V0=10, E=12: k1={k1:.6f}, k2={k2:.6f}")
    print(f"R={R1:.6f}, T={T1:.6f}, R+T={R1+T1:.12f}")

    E2 = 6.0
    kappa = np.sqrt(2.0 * (V0 - E2))
    delta = 1.0 / kappa
    print(f"Escalón E=6: kappa={kappa:.6f}, delta={delta:.6f}")

    # Figura del escalón: R(E), T(E) y perfil evanescente
    E_grid = np.linspace(0.1, 25.0, 600)
    R_grid = np.zeros_like(E_grid)
    T_grid = np.zeros_like(E_grid)
    for i, E in enumerate(E_grid):
        if E <= V0:
            R_grid[i] = 1.0
            T_grid[i] = 0.0
        else:
            kk1 = np.sqrt(2.0 * E)
            kk2 = np.sqrt(2.0 * (E - V0))
            R_grid[i] = ((kk1 - kk2) / (kk1 + kk2))**2
            T_grid[i] = 4.0 * kk1 * kk2 / (kk1 + kk2)**2

    error_unitario = np.max(np.abs(R_grid + T_grid - 1.0))
    print(f"max |R+T-1| en el barrido = {error_unitario:.3e}")

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(E_grid, R_grid, "b-", lw=1.8, label="R(E)")
    ax.plot(E_grid, T_grid, "r-", lw=1.8, label="T(E)")
    ax.axvline(V0, color="k", ls=":", lw=1.2, label="V0 = 10")
    ax.set_xlabel("E (u.a.)")
    ax.set_ylabel("Coeficiente")
    ax.set_title("Reflexión y transmisión del escalón")
    ax.set_ylim(-0.02, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figuras/ej1_escalon.png", dpi=220)
    plt.close(fig)


# Ejercicio 2: pozo cuadrado finito
def potencial_pozo(x, a=2.0, V0=10.0):
    """Potencial del pozo finito simétrico"""
    return np.where(np.abs(x) <= a / 2.0, 0.0, V0)


def rhs_pozo(x, Y, E, a=2.0, V0=10.0):
    """Sistema de cuatro ecuaciones para psi, psi', w, w'"""
    psi, dpsi, w, dw = Y
    q = 2.0 * (potencial_pozo(x, a, V0) - E)
    return np.array([dpsi, q * psi, dw, q * w - 2.0 * psi])


def integrar_pozo(E, paridad, L=2.5, N=1001, a=2.0, V0=10.0):
    """Integra el sistema variacional desde x=0 hasta x=L"""
    x = np.linspace(0.0, L, N)
    h = x[1] - x[0]
    Y = np.zeros((N, 4))
    if paridad == "par":
        Y[0] = [1.0, 0.0, 0.0, 0.0]
    else:
        Y[0] = [0.0, 1.0, 0.0, 0.0]

    for i in range(N - 1):
        Y[i + 1] = rk4_paso(rhs_pozo, x[i], Y[i], h, E, a, V0)
    return x, Y


def F_pozo(E, paridad, L=2.5, N=1001, a=2.0, V0=10.0):
    """Función de disparo F(E)=psi(L)"""
    _, Y = integrar_pozo(E, paridad, L, N, a, V0)
    return Y[-1, 0]


def newton_pozo(E0, paridad, tol=1e-12, max_iter=50):
    """Newton-Raphson variacional para el pozo finito"""
    E = E0
    historia = []
    for _ in range(max_iter):
        _, Y = integrar_pozo(E, paridad)
        F = Y[-1, 0]
        dF = Y[-1, 2]
        if abs(dF) < 1e-15:
            break
        E_nuevo = E - F / dF
        historia.append(abs(E_nuevo - E))
        if abs(E_nuevo - E) < tol:
            E = E_nuevo
            break
        E = E_nuevo
    return E, np.array(historia)


def secante_pozo(E0, E1, paridad, tol=1e-12, max_iter=60):
    """Método de la secante para el pozo finito"""
    f0 = F_pozo(E0, paridad)
    f1 = F_pozo(E1, paridad)
    historia = []
    for _ in range(max_iter):
        if abs(f1 - f0) < 1e-15:
            break
        E2 = E1 - f1 * (E1 - E0) / (f1 - f0)
        historia.append(abs(E2 - E1))
        if abs(E2 - E1) < tol:
            E1 = E2
            break
        E0, f0 = E1, f1
        E1, f1 = E2, F_pozo(E2, paridad)
    return E1, np.array(historia)


def raices_exactas_pozo(a=2.0, V0=10.0):
    """Raíces exactas de las ecuaciones trascendentes del pozo finito"""

    def f_par(E):
        k = np.sqrt(2.0 * E)
        kappa = np.sqrt(2.0 * (V0 - E))
        return k * np.sin(k * a / 2.0) - kappa * np.cos(k * a / 2.0)

    def f_impar(E):
        k = np.sqrt(2.0 * E)
        kappa = np.sqrt(2.0 * (V0 - E))
        return k * np.cos(k * a / 2.0) + kappa * np.sin(k * a / 2.0)

    raices = []
    for f in (f_par, f_impar):
        E_prev = 1e-6
        f_prev = f(E_prev)
        for E in np.linspace(1e-5, V0 - 1e-6, 5000):
            f_act = f(E)
            if f_prev * f_act < 0:
                raiz = biseccion(f, E_prev, E)
                raices.append(raiz)
            E_prev, f_prev = E, f_act
    return np.sort(np.array(raices))


def normalizar_pozo(x_pos, psi_pos, paridad, L=2.5):
    """Reconstruye psi en [-L,L] según la paridad y la normaliza"""
    if paridad == "par":
        psi_full = np.concatenate([psi_pos[:0:-1], psi_pos])
    else:
        psi_full = np.concatenate([-psi_pos[:0:-1], psi_pos])
    x_full = np.concatenate([-x_pos[:0:-1], x_pos])
    norma = np.trapz(np.abs(psi_full)**2, x_full)
    return x_full, psi_full / np.sqrt(norma)


def ejercicio_2():
    """Pozo finito: paso manual, disparo variacional y validación"""
    print("\nEjercicio 2")
    print("Paso manual RK4 para E=0.80, h=0.10, V=0")
    E_manual = 0.80
    h = 0.10
    Y = np.array([1.0, 0.0, 0.0, 0.0])
    x0 = 0.0
    k1 = rhs_pozo(x0, Y, E_manual)
    k2 = rhs_pozo(x0 + h / 2.0, Y + h * k1 / 2.0, E_manual)
    k3 = rhs_pozo(x0 + h / 2.0, Y + h * k2 / 2.0, E_manual)
    k4 = rhs_pozo(x0 + h, Y + h * k3, E_manual)
    Y1 = Y + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    print("k1 =", k1)
    print("k2 =", k2)
    print("k3 =", k3)
    print("k4 =", k4)
    print("Y(0.10) =", Y1)

    raices_teo = raices_exactas_pozo()
    print("Raíces exactas:", raices_teo)

    # Búsqueda de los tres primeros estados por barrido y Newton
    estados = []
    for paridad in ("par", "impar"):
        E_prev = 0.05
        f_prev = F_pozo(E_prev, paridad)
        for E in np.linspace(0.06, 9.95, 1200):
            f_act = F_pozo(E, paridad)
            if f_prev * f_act < 0:
                E_ini = 0.5 * (E_prev + E)
                E_num, hist_newton = newton_pozo(E_ini, paridad)
                E_sec, hist_sec = secante_pozo(E_ini - 0.05, E_ini + 0.05, paridad)
                estados.append({
                    "paridad": paridad,
                    "E": E_num,
                    "hist_newton": hist_newton,
                    "hist_sec": hist_sec,
                    "E_sec": E_sec,
                })
            E_prev, f_prev = E, f_act

    estados = sorted(estados, key=lambda d: d["E"])[:3]
    print("La caja completa tiene N=2001 y h=0.0025; por paridad se integra")
    print("la mitad con N=1001, que es la misma malla física")
    print("\nEstados ligados del pozo finito")
    print("n\tE_num\t\tE_teo\t\tE_inf\t\terror rel.\titer Newton\titer secante")
    for i, est in enumerate(estados, start=1):
        E_teo = raices_teo[i - 1]
        err = abs(est["E"] - E_teo) / E_teo
        E_inf = i**2 * np.pi**2 / (2.0 * 2.0**2)
        print(f"{i}\t{est['E']:.9f}\t{E_teo:.9f}\t{E_inf:.6f}\t{err:.3e}\t{len(est['hist_newton'])}\t\t{len(est['hist_sec'])}")
        est["E_teo"] = E_teo
        est["n"] = i

    # Autofunciones normalizadas, nodos y ortogonalidad
    funciones = []
    for est in estados:
        x_pos, Y = integrar_pozo(est["E"], est["paridad"])
        x_full, psi_full = normalizar_pozo(x_pos, Y[:, 0], est["paridad"])
        umbral = 1e-6 * np.max(np.abs(psi_full))
        indices = np.where(np.abs(psi_full) > umbral)[0]
        nodos = 0
        for j in range(len(indices) - 1):
            if psi_full[indices[j]] * psi_full[indices[j + 1]] < 0.0:
                nodos += 1
        funciones.append((x_full, psi_full))
        est["nodos"] = nodos
        print(f"Estado {est['n']}: nodos interiores = {nodos}")

    print("Matriz de ortogonalidad:")
    for i, (_, psi_i) in enumerate(funciones):
        fila = []
        for j, (_, psi_j) in enumerate(funciones):
            fila.append(np.trapz(psi_i * psi_j, funciones[0][0]))
        print("  ", ["%.3e" % v for v in fila])

    # Figura: potencial y autofunciones; convergencia
    x_plot = funciones[0][0]
    V_plot = potencial_pozo(x_plot) / 10.0
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].plot(x_plot, V_plot, color="0.4", lw=2.0, label="V(x)/V0")
    offsets = [0.0, 1.25, 2.50]
    for k, (xf, psif) in enumerate(funciones):
        ax[0].plot(xf, psif + offsets[k], lw=1.7, label=f"$\\psi_{k+1}(x)$")
        ax[0].axhline(offsets[k], color="k", ls=":", lw=0.6)
    ax[0].set_xlim(-2.5, 2.5)
    ax[0].set_xlabel("x (u.a.)")
    ax[0].set_ylabel("V/V0 y autofunciones desplazadas")
    ax[0].set_title("Pozo finito: primeros tres estados")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    for k, est in enumerate(estados):
        ax[1].semilogy(np.arange(1, len(est["hist_newton"]) + 1),
                       est["hist_newton"], "o-", lw=1.2,
                       label=f"Newton n={k+1}")
        ax[1].semilogy(np.arange(1, len(est["hist_sec"]) + 1),
                       est["hist_sec"], "s--", lw=1.0,
                       label=f"Secante n={k+1}")
    ax[1].set_xlabel("Iteración k")
    ax[1].set_ylabel(r"$|\Delta E^{(k)}|$")
    ax[1].set_title("Convergencia de los autovalores")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("figuras/ej2_pozo.png", dpi=220)
    plt.close(fig)

    return estados, raices_teo


# Ejercicio 3: tunelamiento por disparo inverso
def potencial_barrera(x, b=0.8, V0=10.0):
    """Barrera rectangular de altura V0 entre 0 y b"""
    return np.where((x >= 0.0) & (x <= b), V0, 0.0)


def transmision_exacta(E, b=0.8, V0=10.0):
    """Coeficiente de transmisión exacto de la barrera rectangular"""
    if E < V0:
        kappa = np.sqrt(2.0 * (V0 - E))
        return 1.0 / (1.0 + V0**2 * np.sinh(kappa * b)**2 /
                      (4.0 * E * (V0 - E)))
    if E > V0:
        k2 = np.sqrt(2.0 * (E - V0))
        return 1.0 / (1.0 + V0**2 * np.sin(k2 * b)**2 /
                      (4.0 * E * (E - V0)))
    return 1.0 / (1.0 + V0 * b**2 / 2.0)


def disparo_inverso(E, b=0.8, V0=10.0, Nb=801):
    """Integra la ecuación de Schrödinger compleja desde x=b hasta x=0"""
    k = np.sqrt(2.0 * E)
    x = np.linspace(b, 0.0, Nb)
    dx = x[1] - x[0]
    psi = np.zeros(Nb, dtype=complex)
    dpsi = np.zeros(Nb, dtype=complex)
    psi[0] = 1.0 + 0.0j
    dpsi[0] = 1j * k

    for i in range(Nb - 1):
        xi = x[i]
        xm = xi + 0.5 * dx
        xn = xi + dx
        q1 = 2.0 * (potencial_barrera(xi, b, V0) - E)
        qm = 2.0 * (potencial_barrera(xm, b, V0) - E)
        q4 = 2.0 * (potencial_barrera(xn, b, V0) - E)

        k1_1 = dpsi[i]
        k1_2 = q1 * psi[i]
        k2_1 = dpsi[i] + 0.5 * dx * k1_2
        k2_2 = qm * (psi[i] + 0.5 * dx * k1_1)
        k3_1 = dpsi[i] + 0.5 * dx * k2_2
        k3_2 = qm * (psi[i] + 0.5 * dx * k2_1)
        k4_1 = dpsi[i] + dx * k3_2
        k4_2 = q4 * (psi[i] + dx * k3_1)

        psi[i + 1] = psi[i] + (dx / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
        dpsi[i + 1] = dpsi[i] + (dx / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)

    A = 0.5 * (psi[-1] + dpsi[-1] / (1j * k))
    B = 0.5 * (psi[-1] - dpsi[-1] / (1j * k))
    T = 1.0 / np.abs(A)**2
    R = np.abs(B)**2 / np.abs(A)**2
    return T, R, x, psi, dpsi, A, B


def perfil_barrera(E, b=0.8, V0=10.0, Nb=801):
    """Construye |psi(x)|^2 a izquierda, dentro y a la derecha de la barrera"""
    T, R, x_bar, psi_bar, dpsi_bar, A, B = disparo_inverso(E, b, V0, Nb)
    k = np.sqrt(2.0 * E)

    # La integración regresa desde b hasta 0; se ordena de 0 a b
    x_in = x_bar[::-1]
    psi_in = psi_bar[::-1]

    x_izq = np.linspace(-2.0, 0.0, 500, endpoint=False)
    psi_izq = A * np.exp(1j * k * x_izq) + B * np.exp(-1j * k * x_izq)

    x_der = np.linspace(b, 2.0, 500)
    psi_der = np.exp(1j * k * (x_der - b))

    x_full = np.concatenate([x_izq, x_in, x_der])
    psi_full = np.concatenate([psi_izq, psi_in, psi_der])
    rho = np.abs(psi_full)**2
    rho = rho / np.max(rho)
    return x_full, rho, T, R


def ejercicio_3():
    """Barrera rectangular: T(E), perfiles y atenuación exponencial"""
    print("\nEjercicio 3")
    V0 = 10.0
    b = 0.8
    E = 5.0
    kappa = np.sqrt(2.0 * (V0 - E))
    T_ex = transmision_exacta(E, b, V0)
    T_aprox = (16.0 * E * (V0 - E) / V0**2) * np.exp(-2.0 * kappa * b)
    print(f"E=5: kappa={kappa:.6f}, T_exacto={T_ex:.8f}, T_aprox={T_aprox:.8f}")
    print(f"Error relativo de Taprox = {abs(T_aprox-T_ex)/T_ex:.6f}")

    energias = np.linspace(0.5, 18.5, 500)
    T_num = []
    T_teo = []
    R_num = []
    for Ee in energias:
        Tn, Rn, _, _, _, _, _ = disparo_inverso(Ee, b, V0, 801)
        T_num.append(Tn)
        R_num.append(Rn)
        T_teo.append(transmision_exacta(Ee, b, V0))
    T_num = np.array(T_num)
    R_num = np.array(R_num)
    T_teo = np.array(T_teo)
    error_unidad = np.max(np.abs(R_num + T_num - 1.0))
    print(f"max |R+T-1| = {error_unidad:.3e}")

    E_res = V0 + np.pi**2 / (2.0 * b**2)
    print(f"Primera resonancia: E_res = {E_res:.6f}")

    x5, rho5, T5, R5 = perfil_barrera(5.0, b, V0, 801)
    xr, rhor, Tres, Rres = perfil_barrera(E_res, b, V0, 801)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].plot(energias, T_num, "b-", lw=1.8, label="T numérico RK4")
    ax[0].plot(energias, T_teo, "r--", lw=1.4, label="T exacto")
    ax[0].axvline(V0, color="k", ls=":", lw=1.1, label="V0 = 10")
    ax[0].axvline(E_res, color="g", ls="-.", lw=1.0, label="E_res,1")
    ax[0].set_xlabel("E (u.a.)")
    ax[0].set_ylabel("T(E)")
    ax[0].set_title("Transmisión por tunelamiento")
    ax[0].set_ylim(-0.02, 1.05)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    ax[1].plot(x5, rho5, "b-", lw=1.8, label="E = 5")
    ax[1].plot(xr, rhor, "g--", lw=1.6, label="E_res,1")
    ax[1].axvspan(0.0, b, color="gray", alpha=0.2, label="barrera")
    ax[1].axvline(0.0, color="k", ls=":", lw=0.9)
    ax[1].axvline(b, color="k", ls=":", lw=0.9)
    ax[1].set_xlabel("x (u.a.)")
    ax[1].set_ylabel(r"$|\psi(x)|^2$ normalizada")
    ax[1].set_title("Perfiles dentro y fuera de la barrera")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figuras/ej3_tunel.png", dpi=220)
    plt.close(fig)

    # Estudio de atenuación con el espesor.
    espesores = np.array([0.4, 0.8, 1.2, 1.6])
    T_espesor = np.array([disparo_inverso(5.0, bb, V0, 801)[0] for bb in espesores])
    T_espesor_teo = np.array([transmision_exacta(5.0, bb, V0) for bb in espesores])
    coef = np.polyfit(espesores[1:], np.log(T_espesor[1:]), 1)
    print("Atenuación T(b):", T_espesor)
    print(f"Pendiente ajustada = {coef[0]:.6f}; -2 kappa = {-2.0*kappa:.6f}")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.semilogy(espesores, T_espesor, "bo-", lw=1.8, label="RK4 inverso")
    ax.semilogy(espesores, T_espesor_teo, "r--", lw=1.4, label="Exacto")
    ax.set_xlabel("b (u.a.)")
    ax.set_ylabel("T(E=5)")
    ax.set_title("Atenuación exponencial por espesor")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("figuras/ej3_atenuacion.png", dpi=220)
    plt.close(fig)

    return energias, T_num, T_teo, error_unidad, E_res, T_espesor, coef[0]


# Ejercicio 4: oscilador armónico cuántico
def potencial_armonico(x):
    """Potencial 1/2 x^2 en unidades naturales"""
    return 0.5 * x**2


def rhs_armonico(x, Y, E):
    """Sistema variacional para el oscilador armónico"""
    psi, dpsi, w, dw = Y
    q = 2.0 * (potencial_armonico(x) - E)
    return np.array([dpsi, q * psi, dw, q * w - 2.0 * psi])


def integrar_armonico(E, paridad, L=6.0, N=1501):
    """Integra desde x=0 hasta L para el oscilador armónico"""
    x = np.linspace(0.0, L, N)
    h = x[1] - x[0]
    Y = np.zeros((N, 4))
    if paridad == "par":
        Y[0] = [1.0, 0.0, 0.0, 0.0]
    else:
        Y[0] = [0.0, 1.0, 0.0, 0.0]
    for i in range(N - 1):
        Y[i + 1] = rk4_paso(rhs_armonico, x[i], Y[i], h, E)
    return x, Y


def F_armonico(E, paridad, L=6.0, N=1501):
    """Función de disparo para el oscilador armónico"""
    _, Y = integrar_armonico(E, paridad, L, N)
    return Y[-1, 0]


def newton_armonico(E0, paridad, tol=1e-12, max_iter=50, L=6.0, N=1501):
    """Newton-Raphson variacional para el oscilador armónico"""
    E = E0
    historia = []
    for _ in range(max_iter):
        _, Y = integrar_armonico(E, paridad, L, N)
        F = Y[-1, 0]
        dF = Y[-1, 2]
        if abs(dF) < 1e-15:
            break
        E_nuevo = E - F / dF
        historia.append(abs(E_nuevo - E))
        if abs(E_nuevo - E) < tol:
            E = E_nuevo
            break
        E = E_nuevo
    return E, np.array(historia)


def normalizar_armonico(x_pos, psi_pos, paridad, L=6.0):
    """Reconstruye y normaliza la autofunción del oscilador"""
    if paridad == "par":
        psi_full = np.concatenate([psi_pos[:0:-1], psi_pos])
    else:
        psi_full = np.concatenate([-psi_pos[:0:-1], psi_pos])
    x_full = np.concatenate([-x_pos[:0:-1], x_pos])
    norma = np.trapz(np.abs(psi_full)**2, x_full)
    return x_full, psi_full / np.sqrt(norma)


def ejercicio_4():
    """Oscilador armónico: cinco niveles por disparo par/impar"""
    print("\nEjercicio 4")
    L = 6.0
    N = 1501
    niveles = []
    for n in range(5):
        paridad = "par" if n % 2 == 0 else "impar"
        E_aprox = n + 0.5
        E_ini = E_aprox - 0.1 + 0.02 * n
        E_num, hist = newton_armonico(E_ini, paridad, L=L, N=N)
        niveles.append({"n": n, "paridad": paridad, "E": E_num,
                        "E_exacta": E_aprox, "hist": hist})
        print(f"n={n}: E_num={E_num:.9f}, E_exacta={E_aprox:.9f}, "
              f"error={abs(E_num-E_aprox):.3e}")

    funciones = []
    for niv in niveles:
        x_pos, Y = integrar_armonico(niv["E"], niv["paridad"], L, N)
        x_full, psi_full = normalizar_armonico(x_pos, Y[:, 0], niv["paridad"], L)
        funciones.append((x_full, psi_full))
        niv["xret"] = np.sqrt(2.0 * niv["E_exacta"])

    print("\nTabla del oscilador armónico")
    print("n\tE_num\t\tE_exacta\tx_ret\terror")
    for niv in niveles:
        print(f"{niv['n']}\t{niv['E']:.9f}\t{niv['E_exacta']:.6f}\t"
              f"{niv['xret']:.6f}\t{abs(niv['E']-niv['E_exacta']):.3e}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    x_plot = funciones[0][0]
    ax[0].plot(x_plot, potencial_armonico(x_plot), color="0.4", lw=2.0,
               label=r"$V(x)=x^2/2$")
    for niv, (xf, psif) in zip(niveles, funciones):
        ax[0].plot(xf, psif + niv["E"], lw=1.6,
                   label=f"$\\psi_{niv['n']}(x)+E_{niv['n']}$")
        ax[0].axhline(niv["E"], color="k", ls=":", lw=0.5)
    ax[0].set_xlim(-6, 6)
    ax[0].set_ylim(0, 18)
    ax[0].set_xlabel("x (u.a.)")
    ax[0].set_ylabel("Energía (u.a.)")
    ax[0].set_title("Autofunciones desplazadas sobre V(x)")
    ax[0].legend(fontsize=6)
    ax[0].grid(alpha=0.3)

    for niv in niveles:
        ax[1].semilogy(np.arange(1, len(niv["hist"]) + 1), niv["hist"],
                       "o-", lw=1.0, label=f"n={niv['n']}")
    ax[1].set_xlabel("Iteración k")
    ax[1].set_ylabel(r"$|\Delta E^{(k)}|$")
    ax[1].set_title("Convergencia de Newton-Raphson")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("figuras/ej4_oscilador.png", dpi=220)
    plt.close(fig)

    return niveles


if __name__ == "__main__":
    ejercicio_1()
    ejercicio_2()
    ejercicio_3()
    ejercicio_4()
