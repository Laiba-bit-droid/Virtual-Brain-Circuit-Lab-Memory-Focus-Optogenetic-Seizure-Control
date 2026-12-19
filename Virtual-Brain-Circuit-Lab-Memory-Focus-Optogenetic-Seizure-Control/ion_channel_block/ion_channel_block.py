"""
Project 1: Ion-channel block in a Hodgkin-Huxley-type neuron (Brian2)

Question: how does reducing sodium (TTX-like) or potassium (TEA-like)
conductance change spiking?

Model: conductance-based (Traub-Miles / Hodgkin-Huxley-type) single-compartment
neuron, as in the Brian2 documentation example. Not the original 1952 squid axon.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")           # remove this line if you want plots to pop up
import matplotlib.pyplot as plt
from brian2 import *

prefs.codegen.target = "numpy"  # avoids C++ compiler problems (e.g. on Windows)

# ---------------- Parameters ----------------
area = 20000 * umetre**2
Cm = 1 * ufarad / cm**2 * area
gl = 5e-5 * siemens / cm**2 * area
El, EK, ENa, VT = -65 * mV, -90 * mV, 50 * mV, -63 * mV
G_NA0 = 100 * msiemens / cm**2 * area
G_KD0 = 30 * msiemens / cm**2 * area

eqs = """
dv/dt = (gl*(El-v) - g_na*(m*m*m)*h*(v-ENa) - g_kd*(n*n*n*n)*(v-EK) + I)/Cm : volt
dm/dt = 0.32*(mV**-1)*4*mV/exprel((13.*mV-v+VT)/(4*mV))/ms*(1-m)-0.28*(mV**-1)*5*mV/exprel((v-VT-40.*mV)/(5*mV))/ms*m : 1
dn/dt = 0.032*(mV**-1)*5*mV/exprel((15.*mV-v+VT)/(5*mV))/ms*(1.-n)-.5*exp((10.*mV-v+VT)/(40.*mV))/ms*n : 1
dh/dt = 0.128*exp((17.*mV-v+VT)/(18.*mV))/ms*(1.-h)-4./(1+exp((40.*mV-v+VT)/(5.*mV)))/ms*h : 1
I : amp
"""

def make_group(n, na_scale=1.0, kd_scale=1.0):
    ns = dict(Cm=Cm, gl=gl, El=El, EK=EK, ENa=ENa, VT=VT,
              g_na=G_NA0 * na_scale, g_kd=G_KD0 * kd_scale)
    g = NeuronGroup(n, eqs, threshold="v > -40*mV", refractory="v > -40*mV",
                    method="exponential_euler", namespace=ns)
    g.v = El
    return g

# ---------------- Experiment A: voltage traces ----------------
conditions = [("Control", 1.0, 1.0), ("Na x0.3 (partial TTX-like)", 0.3, 1.0),
              ("Na x0.0 (full TTX-like)", 0.0, 1.0), ("K x0.0 (TEA-like)", 1.0, 0.0)]
fig, axes = plt.subplots(len(conditions), 1, figsize=(7, 8), sharex=True)
for ax, (label, na, kd) in zip(axes, conditions):
    start_scope()
    g = make_group(1, na, kd)
    g.I = 0.5 * nA
    M = StateMonitor(g, "v", record=0)
    run(200 * ms)
    ax.plot(M.t / ms, M.v[0] / mV, lw=1)
    ax.set_ylabel("V (mV)"); ax.set_title(label, fontsize=9, loc="left")
axes[-1].set_xlabel("Time (ms)")
plt.tight_layout(); plt.savefig("fig1_voltage_traces.png", dpi=200); plt.close()

# ---------------- Experiment B: f-I curves ----------------
N, T = 30, 1 * second
I_max = 0.7 * nA
I_vals = np.arange(N) / N * I_max

def fi_curve(na_scale=1.0, kd_scale=1.0):
    start_scope()
    g = make_group(N, na_scale, kd_scale)
    g.I = "I_max * i / N"
    S = SpikeMonitor(g)
    run(T)
    return np.array(S.count / T)  # Hz

na_scales = [1.0, 0.6, 0.3, 0.2, 0.1, 0.0]
kd_scales = [1.0, 0.5, 0.0]
rows = []
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for s in na_scales:
    r = fi_curve(na_scale=s)
    a1.plot(I_vals / nA, r, "o-", ms=3, label=f"g_Na x{s}")
    rows.append(("Na", s, r))
for s in kd_scales:
    r = fi_curve(kd_scale=s)
    a2.plot(I_vals / nA, r, "o-", ms=3, label=f"g_K x{s}")
    rows.append(("K", s, r))
a1.set_title("Sodium conductance reduced (TTX-like)"); a2.set_title("Potassium conductance reduced (TEA-like)")
for a in (a1, a2):
    a.set_xlabel("Input current (nA)"); a.legend(fontsize=8)
a1.set_ylabel("Firing rate (Hz)")
plt.tight_layout(); plt.savefig("fig2_fI_curves.png", dpi=200); plt.close()

# ---------------- Summary table ----------------
with open("results_summary.csv", "w") as f:
    f.write("channel,scale,rheobase_nA,max_rate_Hz\n")
    for ch, s, r in rows:
        idx = np.where(r > 0)[0]
        rheo = f"{I_vals[idx[0]]/nA:.3f}" if len(idx) else "no spikes"
        f.write(f"{ch},{s},{rheo},{r.max():.0f}\n")
print(open("results_summary.csv").read())
