"""2NO + O2 -> 2NO2 의 음의 온도 의존성 검증.

모델 A (사전 평형):  2NO <=> (NO)2 (K),  (NO)2 + O2 -> 2NO2 (k2)
    d[NO2]/dt = 2 K k2 [NO]^2 [O2]   -> k_eff = K*k2
모델 B (완전 ODE):  정반응 kf, 역반응 kr = kf/K 를 명시하고 solve_ivp 로 적분.

단위: 농도 cm^-3, 시간 s, k_eff cm^6 molecule^-2 s^-1, 에너지 J/mol.
데이터가 구속하는 것은 K*k2 의 곱뿐이다. K298, kf, D 는 가정값이며
아래에서 민감도를 확인한다.
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = 8.314462  # J/mol/K

def k_iupac(T):  # IUPAC 권고식, 270-600 K
    return 3.3e-39 * np.exp(530.0 / T)

# --- 1. 권고식 자체의 성질 -------------------------------------------------
T = np.linspace(270, 600, 34)
k = k_iupac(T)
Ea_app = -R * 530.0  # J/mol, E/R = -530 K
print(f"k(298) = {k_iupac(298):.3e}  (IUPAC 표: 2.0e-38)")
print(f"겉보기 Ea = {Ea_app/1e3:.2f} kJ/mol (E/R = -530 K, 불확도 +-400 K -> "
      f"{-R*(530+400)/1e3:.1f} ~ {-R*(530-400)/1e3:.1f} kJ/mol)")

# --- 2. 이합체 모델의 매개변수 --------------------------------------------
def make_params(D_kcal, K298=1e-21):
    """D: (NO)2 결합 에너지(kcal/mol). K298: cm^3/molecule 단위 평형상수(가정)."""
    D = D_kcal * 4184.0
    # K(T) = K298 exp[D/R (1/T - 1/298)],  k2(T) = A2 exp(-Ea2/RT)
    # K*k2 = k_iupac 이도록 Ea2 와 A2 결정: E_obs = -D + Ea2 = -R*530
    Ea2 = D - R * 530.0
    k2_298 = k_iupac(298.0) / K298
    A2 = k2_298 * np.exp(Ea2 / (R * 298.0))
    return D, Ea2, A2, K298

def K_of_T(T, D, K298):
    return K298 * np.exp(D / R * (1 / T - 1 / 298.0))

def k2_of_T(T, Ea2, A2):
    return A2 * np.exp(-Ea2 / (R * T))

for Dk in (1.8, 2.0, 2.3):
    D, Ea2, A2, K298 = make_params(Dk)
    print(f"D = {Dk} kcal/mol ({D/1e3:.2f} kJ/mol) -> Ea2 = {Ea2/1e3:.2f} kJ/mol")

# --- 3. 완전 ODE vs 사전 평형 ---------------------------------------------
def rhs(t, y, kf, kr, k2):
    NO, O2, DIM, NO2 = y
    r_f = kf * NO * NO - kr * DIM
    r_2 = k2 * DIM * O2
    return [-2 * r_f, -r_2, r_f - r_2, 2 * r_2]

def run_ode(Tk, NO0, O2_0, Dk=2.0, K298=1e-21, kf=1e-13, tend=None):
    D, Ea2, A2, _ = make_params(Dk, K298)
    K = K_of_T(Tk, D, K298)
    k2 = k2_of_T(Tk, Ea2, A2)
    kr = kf / K
    keff = K * k2
    if tend is None:
        tend = 5.0 / (2 * keff * NO0 * O2_0)
    sol = solve_ivp(rhs, (0, tend), [NO0, O2_0, 0.0, 0.0], args=(kf, kr, k2),
                    method="LSODA", rtol=1e-10, atol=1e-6, dense_output=True)
    return sol, keff, kr, k2, tend

def run_preeq(Tk, NO0, O2_0, tend):
    keff = k_iupac(Tk)
    f = lambda t, y: [-2 * keff * y[0] ** 2 * y[1], -keff * y[0] ** 2 * y[1],
                      2 * keff * y[0] ** 2 * y[1]]
    return solve_ivp(f, (0, tend), [NO0, O2_0, 0.0], method="LSODA",
                     rtol=1e-10, atol=1e-6, dense_output=True)

NO0 = O2_0 = 1e18
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
print("\n완전 ODE vs 사전 평형 (NO2 생성량의 최대 상대 편차)")
for Tk, c in ((250, "C0"), (298, "C1"), (400, "C2"), (600, "C3")):
    sol, keff, kr, k2, tend = run_ode(Tk, NO0, O2_0)
    pe = run_preeq(Tk, NO0, O2_0, tend)
    tt = np.linspace(0, tend, 400)
    full = sol.sol(tt)[3]; eq = NO0 - pe.sol(tt)[0]
    m = full > 0.02 * NO0
    dev = np.max(np.abs(full[m] - eq[m]) / eq[m])
    print(f"T={Tk} K  tau_rxn={tend/5:.2e} s  1/kr={1/kr:.1e} s  max dev={dev:.2%}")
    ax[0].plot(tt / tend, full / NO0, c, label=f"{Tk} K ODE")
    ax[0].plot(tt / tend, eq / NO0, c + "--", lw=1)
ax[0].set(xlabel="t / t_end", ylabel="[NO2]/[NO]0", title="Full ODE (solid) vs pre-equilibrium (dashed)")
ax[0].legend(fontsize=8)

# --- 4. k(T), Arrhenius 그림, 구성 요소 ------------------------------------
ax[1].semilogy(T, k, "k-", label="IUPAC: 3.3e-39 exp(530/T)")
ax[1].set(xlabel="T / K", ylabel="k / cm$^6$ molecule$^{-2}$ s$^{-1}$", title="Negative T dependence")
ax[1].legend(fontsize=8)
for Dk, ls in ((1.8, ":"), (2.0, "-"), (2.3, "--")):
    D, Ea2, A2, K298 = make_params(Dk)
    ax[2].semilogy(1000 / T, K_of_T(T, D, K298) * k2_of_T(T, Ea2, A2), "k", ls=ls,
                   label=f"K*k2, D={Dk}")
ax[2].semilogy(1000 / T, k, "r.", ms=4, label="IUPAC")
ax[2].set(xlabel="1000/T / K$^{-1}$", ylabel="k", title="Arrhenius plot (slope>0 => Ea<0)")
ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig("no_oxidation.png", dpi=130)

# --- 5. 검증: 선형 회귀로 E/R 복원, 민감도 ---------------------------------
slope, _ = np.polyfit(1 / T, np.log(k), 1)
print(f"\nln k vs 1/T 기울기 = {slope:.1f} K (기대 530)")
# 사전 평형이 성립하는 한 K298, kf 를 바꿔도 NO2 곡선이 같아야 한다.
for K298, kf in ((1e-21, 1e-13), (1e-23, 1e-13), (1e-21, 1e-11)):
    sol, keff, kr, k2, tend = run_ode(298, NO0, O2_0, K298=K298, kf=kf, tend=1/(2*k_iupac(298)*NO0*O2_0)*5)
    print(f"K298={K298:.0e} kf={kf:.0e}: [NO2](t_end)/NO0 = {sol.y[3,-1]/NO0:.5f}, 1/kr={1/kr:.1e} s")
# 균형 반응 엔탈피 (표준 생성엔탈피, 기억값 -> 원문 대조 필요)
dHf = {"NO": 91.29, "NO2": 34.19}  # kJ/mol, 298 K (NIST-JANAF 값으로 기억, 미검증)
print(f"ΔH° = {2*dHf['NO2']-2*dHf['NO']:.1f} kJ/mol (IUPAC 표: -114.1)")
