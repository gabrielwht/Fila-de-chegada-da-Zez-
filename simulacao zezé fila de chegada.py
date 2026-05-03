"""
Simulação de Fila M/M/1 — Método da Transformada Inversa
Metodologia: Chwif e Medina
Parâmetros: lambda=1, mu=2, N=1000 clientes, 5 replicações
"""

import math
import random
import statistics
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import numpy as np

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.spines.top'] = False
matplotlib.rcParams['axes.spines.right'] = False

# ─── Parâmetros ───────────────────────────────────────────────────────────────
LAMBDA   = 1.0   # taxa de chegada (chegadas/min)
MU       = 2.0   # taxa de atendimento (atend./min)
N        = 10000  # clientes por replicação
REPS     = 5     # número de replicações
WQ_TEOR  = LAMBDA / (MU * (MU - LAMBDA))   # = 0.5 min
RHO_TEOR = LAMBDA / MU                     # = 0.5
random.seed()  # inicializa com entropia do sistema (tempo atual)
SEEDS = [random.randint(1, 999999) for _ in range(REPS)]
print(f"Seeds geradas aleatoriamente: {SEEDS}")

# ─── Gerador pela Transformada Inversa ───────────────────────────────────────
def exp_random(rate: float) -> float:
    """Gera X ~ Exp(rate) via transformada inversa: X = -ln(U) / rate"""
    u = random.random()
    return -math.log(1.0 - u) / rate

# ─── Núcleo da Simulação ──────────────────────────────────────────────────────
def simulate_mm1(lam: float, mu: float, n: int, seed: int):
    """
    Simula fila M/M/1 por evento-a-evento.
    Retorna: (wq_medio, rho, historico_wq_acumulado)
    """
    random.seed(seed)
    clock        = 0.0   # instante de chegada atual
    server_free  = 0.0   # instante em que o servidor fica livre
    total_wait   = 0.0   # soma dos tempos de espera na fila
    total_service= 0.0   # soma dos tempos de serviço (para calcular rho)
    wq_history   = []    # Wq médio acumulado a cada cliente

    for i in range(n):
        # Próxima chegada (Poisson → inter-chegada Exponencial)
        clock       += exp_random(lam)
        # Cliente espera apenas se servidor ocupado
        start_svc    = max(clock, server_free)
        wait_q       = start_svc - clock          # tempo na fila
        service_time = exp_random(mu)             # tempo de serviço
        server_free  = start_svc + service_time

        total_wait   += wait_q
        total_service+= service_time
        wq_history.append(total_wait / (i + 1))   # Wq acumulado até cliente i+1

    wq_mean = total_wait   / n
    rho_sim = total_service / server_free         # fração do tempo que o servidor esteve ocupado
    return wq_mean, rho_sim, wq_history

# ─── Executar 5 Replicações ───────────────────────────────────────────────────
results = []
for rep, seed in enumerate(SEEDS):
    wq_m, rho_s, hist = simulate_mm1(LAMBDA, MU, N, seed)
    results.append({"rep": rep + 1, "wq": wq_m, "rho": rho_s, "hist": hist})

wq_vals  = [r["wq"]  for r in results]
rho_vals = [r["rho"] for r in results]

# ─── Estatísticas Consolidadas ────────────────────────────────────────────────
media_wq  = statistics.mean(wq_vals)
var_wq    = statistics.variance(wq_vals)
media_rho = statistics.mean(rho_vals)
var_rho   = statistics.variance(rho_vals)

# ─── Figura: 5 Gráficos + Tabela de Resultados ───────────────────────────────
PALETTE = ["#2563EB", "#059669", "#DC2626", "#D97706", "#7C3AED"]
clients = list(range(1, N + 1))

fig = plt.figure(figsize=(16, 14), facecolor="#F8F9FA")
fig.suptitle(
    f"Simulação de Fila M/M/1  —  λ=1 ch/min  |  μ=2 at/min  |  10.000 clientes  |  5 Replicações  |  Seeds: {SEEDS}",
    fontsize=14, fontweight="bold", y=0.98, color="#1E293B"
)

gs_top = gridspec.GridSpec(2, 3, figure=fig,
                            top=0.93, bottom=0.38,
                            hspace=0.52, wspace=0.32,
                            left=0.06, right=0.97)

ax_list = []
for i in range(5):
    row, col = divmod(i, 3)
    ax = fig.add_subplot(gs_top[row, col])
    ax_list.append(ax)

# 6ª célula (posição [1,2]) → estatísticas consolidadas em texto
ax_stat = fig.add_subplot(gs_top[1, 2])

for i, r in enumerate(results):
    ax = ax_list[i]
    color = PALETTE[i]
    err_wq  = (r["wq"]  - WQ_TEOR)  / WQ_TEOR  * 100
    err_rho = (r["rho"] - RHO_TEOR) / RHO_TEOR * 100

    ax.plot(clients, r["hist"], color=color, lw=1.4,
            label=f"Wq simulado (≈{r['wq']:.4f})", zorder=3)
    ax.axhline(WQ_TEOR, color="#64748B", lw=1.0, ls="--",
               label=f"Wq teórico ({WQ_TEOR})", zorder=2)

    ax.fill_between(clients, r["hist"], WQ_TEOR,
                    where=[h > WQ_TEOR for h in r["hist"]],
                    alpha=0.08, color=color, interpolate=True)
    ax.fill_between(clients, r["hist"], WQ_TEOR,
                    where=[h <= WQ_TEOR for h in r["hist"]],
                    alpha=0.06, color="#64748B", interpolate=True)

    ax.set_title(f"Replicação {r['rep']}", fontsize=10, fontweight="bold", color="#1E293B", pad=6)
    ax.set_xlabel("Clientes processados", fontsize=8, color="#64748B")
    ax.set_ylabel("Wq médio (min)", fontsize=8, color="#64748B")
    ax.set_xlim(1, N)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=7, colors="#64748B")
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    info = (f"Wq={r['wq']:.4f} ({err_wq:+.1f}%)\n"
            f"ρ={r['rho']:.4f} ({err_rho:+.1f}%)")
    ax.text(0.97, 0.95, info, transform=ax.transAxes,
            fontsize=7.5, va="top", ha="right", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1", lw=0.7))
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", color="#E2E8F0", lw=0.5, zorder=1)

# ─── Painel de Estatísticas Consolidadas ─────────────────────────────────────
ax_stat.set_facecolor("#EFF6FF")
ax_stat.set_xticks([]); ax_stat.set_yticks([])
for spine in ax_stat.spines.values():
    spine.set_edgecolor("#BFDBFE"); spine.set_linewidth(1.2)

lines = [
    ("CONSOLIDAÇÃO", "", True),
    ("", "", False),
    ("  Média das médias (Wq)",  f"{media_wq:.4f} min", False),
    ("  Variância de Wq",        f"{var_wq:.6f}",        False),
    ("  Média de ρ",             f"{media_rho:.4f}",     False),
    ("  Variância de ρ",         f"{var_rho:.6f}",       False),
    ("", "", False),
    ("  Wq teórico",             "0.5000 min",           False),
    ("  ρ teórico",              "0.5000",               False),
    ("", "", False),
    ("  Erro relativo Wq",       f"{abs(media_wq-WQ_TEOR)/WQ_TEOR*100:.2f}%", False),
    ("  Erro relativo ρ",        f"{abs(media_rho-RHO_TEOR)/RHO_TEOR*100:.2f}%", False),
]

y_pos = 0.92
for label, val, is_title in lines:
    if is_title:
        ax_stat.text(0.5, y_pos, label, transform=ax_stat.transAxes,
                     fontsize=9, fontweight="bold", ha="center",
                     color="#1D4ED8")
    elif label:
        ax_stat.text(0.05, y_pos, label, transform=ax_stat.transAxes,
                     fontsize=7.5, ha="left", color="#374151")
        ax_stat.text(0.97, y_pos, val, transform=ax_stat.transAxes,
                     fontsize=7.5, ha="right", fontweight="bold", color="#1E3A8A")
    y_pos -= 0.085

# ─── Tabela Inferior Detalhada ────────────────────────────────────────────────
ax_tbl = fig.add_axes([0.04, 0.02, 0.92, 0.30])
ax_tbl.set_facecolor("#FFFFFF")
ax_tbl.set_xticks([]); ax_tbl.set_yticks([])
for spine in ax_tbl.spines.values():
    spine.set_edgecolor("#CBD5E1"); spine.set_linewidth(0.8)

col_labels = ["Replicação", "Wq médio\n(simulado)", "Wq teórico", "Erro Wq\n(%)",
              "ρ simulado", "ρ teórico", "Erro ρ\n(%)", "Semente"]

table_data = []
for r in results:
    err_wq  = (r["wq"]  - WQ_TEOR)  / WQ_TEOR  * 100
    err_rho = (r["rho"] - RHO_TEOR) / RHO_TEOR * 100
    table_data.append([
        f"Rep. {r['rep']}",
        f"{r['wq']:.4f}",
        f"{WQ_TEOR:.4f}",
        f"{err_wq:+.1f}%",
        f"{r['rho']:.4f}",
        f"{RHO_TEOR:.4f}",
        f"{err_rho:+.1f}%",
        str(SEEDS[r['rep']-1])
    ])

# Linha de consolidação
err_wq_c  = (media_wq  - WQ_TEOR)  / WQ_TEOR  * 100
err_rho_c = (media_rho - RHO_TEOR) / RHO_TEOR * 100
table_data.append([
    "MÉDIA GERAL",
    f"{media_wq:.4f}",
    f"{WQ_TEOR:.4f}",
    f"{err_wq_c:+.1f}%",
    f"{media_rho:.4f}",
    f"{RHO_TEOR:.4f}",
    f"{err_rho_c:+.1f}%",
    "—"
])

tbl = ax_tbl.table(
    cellText=table_data,
    colLabels=col_labels,
    loc="center",
    cellLoc="center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1, 1.9)

for (row, col), cell in tbl.get_celld().items():
    cell.set_edgecolor("#E2E8F0")
    if row == 0:
        cell.set_facecolor("#1E40AF")
        cell.set_text_props(color="white", fontweight="bold", fontsize=8)
    elif row == len(table_data):
        cell.set_facecolor("#DBEAFE")
        cell.set_text_props(fontweight="bold", color="#1E3A8A")
    elif row % 2 == 0:
        cell.set_facecolor("#F8FAFF")
    else:
        cell.set_facecolor("#FFFFFF")

ax_tbl.set_title("Tabela de Resultados Detalhados por Replicação",
                  fontsize=10, fontweight="bold", color="#1E293B",
                  pad=8, loc="left", x=0.0)

import os
output_path = os.path.join(os.getcwd(), "simulacao_mm1.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#F8F9FA")
print(f"Gráfico salvo em: {output_path}")
