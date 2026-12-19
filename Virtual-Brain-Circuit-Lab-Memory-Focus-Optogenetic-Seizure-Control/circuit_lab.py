# %% [markdown]
# # Virtual Brain Circuit Lab: working memory, dopamine and decision speed, seizure-like activity and optogenetic rescue
# Three small, self-contained simulations (all results are model outputs, not measurements):
# 1. **Ring attractor working memory**: how noise and a distractor corrupt a remembered location.
# 2. **Go/NoGo basal-ganglia model**: how dopamine level and learning change reaction time.
# 3. **E/I spiking network (Brian2)**: loss of inhibition gives seizure-like activity; light-activating inhibitory (ChR2-like) cells reduces it.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                  # remove this line to see plots pop up
import matplotlib.pyplot as plt

SEED = 0
os.makedirs("figures", exist_ok=True)   # figures are saved here
summary = []                            # lines written to results_summary.txt

# %% [markdown]
# ## Module 1: ring-attractor working memory (rate model)
# 128 neurons on a ring (preferred angle 0-360 deg). Connections excite nearby angles and inhibit distant ones, so a brief cue
# leaves a self-sustained "bump" of activity that stores the cue location during a delay.

# %%
N = 128
TH = 2 * np.pi * np.arange(N) / N
RING = dict(J0=4, J1=10, thr=0.5, s=0.1)      # inhibition, tuning of excitation, threshold, sigmoid slope

def ring(cue=None, distr=None, sigma=0.0, T=4.0, dt=0.002, tau=0.02, seed=0, J0=4, J1=10, thr=0.5, s=0.1):
    """cue / distr = (start_s, duration_s, angle_rad, strength). Returns rate matrix (time x neurons)."""
    rng = np.random.default_rng(seed)
    W = (-J0 + J1 * np.cos(TH[:, None] - TH[None, :])) / N
    r = np.zeros(N); out = np.zeros((int(T / dt), N))
    for k in range(out.shape[0]):
        t = k * dt; I = np.zeros(N)
        for stim in (cue, distr):
            if stim and stim[0] <= t < stim[0] + stim[1]:
                I += stim[3] * np.exp(3 * (np.cos(TH - stim[2]) - 1))
        u = W @ r + I + sigma * rng.standard_normal(N)
        r += dt / tau * (-r + 1 / (1 + np.exp(-(u - thr) / s)))
        out[k] = r
    return out

def decoded_angle(rates):
    """Population-vector angle (rad) of the final time step."""
    return np.angle((rates[-1] * np.exp(1j * TH)).sum()) % (2 * np.pi)

def ang_err_deg(a, b):
    return np.degrees((a - b + np.pi) % (2 * np.pi) - np.pi)

CUE = np.pi
CUE_STIM = (0.2, 0.3, CUE, 2.0)

# %%
# 1a. Example trials: no distractor vs a 60-degree-away distractor
ex_clean = ring(cue=CUE_STIM, sigma=0.3, seed=3)
ex_dist = ring(cue=CUE_STIM, distr=(1.5, 0.3, CUE + np.radians(60), 1.0), sigma=0.3, seed=3)

# 1b. Noise-driven drift: error SD over trials
sigmas = [0.0, 0.3, 0.6, 1.0]
drift_sd = []
for sg in sigmas:
    errs = [ang_err_deg(decoded_angle(ring(cue=CUE_STIM, sigma=sg, seed=k)), CUE) for k in range(12)]
    drift_sd.append(np.std(errs))

# 1c. Distractor strength vs memory error (near = 60 deg, far = 150 deg away)
strengths = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
dist_err = {}
for sep in (60, 150):
    dist_err[sep] = []
    for A in strengths:
        e = [abs(ang_err_deg(decoded_angle(ring(cue=CUE_STIM, distr=(1.5, 0.3, CUE + np.radians(sep), A),
                                                sigma=0.3, seed=k)), CUE)) for k in range(8)]
        dist_err[sep].append(np.mean(e))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, ex, title in zip(ax[:2], (ex_clean, ex_dist), ("Memory held (no distractor)", "Distractor at +60 deg captures memory")):
    im = a.imshow(ex.T, aspect="auto", origin="lower", extent=[0, 4, 0, 360], cmap="viridis")
    a.set_xlabel("Time (s)"); a.set_ylabel("Preferred angle (deg)"); a.set_title(title, fontsize=9)
ax[2].plot(strengths, dist_err[60], "o-", label="distractor 60 deg away")
ax[2].plot(strengths, dist_err[150], "s-", label="distractor 150 deg away")
ax[2].set_xlabel("Distractor strength"); ax[2].set_ylabel("Memory error at end of delay (deg)"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/fig1_working_memory.png", dpi=200); plt.close()

fig, a = plt.subplots(figsize=(4.5, 3.5))
a.plot(sigmas, drift_sd, "o-"); a.set_xlabel("Noise level (sigma)"); a.set_ylabel("Std of memory error (deg)")
plt.tight_layout(); plt.savefig("figures/fig1b_noise_drift.png", dpi=200); plt.close()
summary.append("MODULE 1 (ring attractor)")
summary.append("Noise drift, error SD (deg) at sigma " + ", ".join(f"{s}:{d:.1f}" for s, d in zip(sigmas, drift_sd)))
for sep in (60, 150):
    summary.append(f"Mean memory error (deg) vs distractor strength, {sep} deg away: " +
                   ", ".join(f"{A}:{e:.0f}" for A, e in zip(strengths, dist_err[sep])))

# %% [markdown]
# ## Module 2: Go/NoGo basal-ganglia model of decision speed and learning
# A response accumulates towards a threshold. The **Go (direct)** pathway pushes it up and the **NoGo (indirect)** pathway pushes it down.
# Dopamine strengthens Go (D1) and weakens NoGo (D2). Rewards teach the model: positive prediction errors raise Go weights, lower NoGo weights.
# This is an abstract rate/accumulator model, not a spiking basal-ganglia model.

# %%
def bg_trial(w_go, w_nogo, dop, rng, thr=1.0, dt=0.005, tau=0.1, sigma=0.35, tmax=1.5, nondec=0.15):
    drive = (1 + dop) * w_go - (1 - dop) * w_nogo
    x = 0.0
    for k in range(int(tmax / dt)):
        x += dt / tau * (-0.5 * x + drive) + sigma * np.sqrt(dt) * rng.standard_normal()
        if x >= thr:
            return nondec + k * dt
    return np.nan                                   # omission (no response)

def bg_session(dop, n_trials=200, p_reward=0.8, alpha=0.08, seed=0):
    rng = np.random.default_rng(seed)
    w_go, w_nogo, V = 1.0, 0.4, 0.0
    rts = np.full(n_trials, np.nan)
    for i in range(n_trials):
        rt = bg_trial(w_go, w_nogo, dop, rng); rts[i] = rt
        if not np.isnan(rt):                        # learning only happens after a response
            delta = (1.0 if rng.random() < p_reward else 0.0) - V
            V += 0.1 * delta
            w_go = np.clip(w_go + alpha * (1 + dop) * delta, 0.2, 3.0)
            w_nogo = np.clip(w_nogo - alpha * (1 - dop) * delta, 0.2, 3.0)
    return rts

# %%
dops = [-0.4, -0.3, -0.2, 0.0, 0.2]
n_sess, block = 30, 20
res = {d: np.array([bg_session(d, seed=s) for s in range(n_sess)]) for d in dops}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
summary.append("MODULE 2 (Go/NoGo)")
for d in dops:
    R = res[d]; nb = R.shape[1] // block
    mean_rt = [np.nanmean(R[:, b * block:(b + 1) * block]) if np.isfinite(R[:, b * block:(b + 1) * block]).any() else np.nan for b in range(nb)]
    omis = [np.isnan(R[:, b * block:(b + 1) * block]).mean() for b in range(nb)]
    ax[0].plot(np.arange(nb) * block + block / 2, mean_rt, "o-", ms=3, label=f"dopamine {d:+.1f}")
    ax[1].plot(np.arange(nb) * block + block / 2, omis, "o-", ms=3, label=f"dopamine {d:+.1f}")
    summary.append(f"dopamine {d:+.1f}: first-block RT {mean_rt[0]:.3f}s, last-block RT {mean_rt[-1]:.3f}s, "
                   f"omissions first {omis[0]:.2f}, last {omis[-1]:.2f}")
ax[0].set_xlabel("Trial"); ax[0].set_ylabel("Mean reaction time (s)"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("Trial"); ax[1].set_ylabel("Fraction of trials with no response")
plt.tight_layout(); plt.savefig("figures/fig2_go_nogo_rt.png", dpi=200); plt.close()

# %% [markdown]
# ## Module 3: E/I spiking network (Brian2): seizure-like activity and optogenetic rescue
# 800 excitatory + 200 inhibitory leaky integrate-and-fire neurons with random connectivity (Vogels-Abbott-style CUBA network).
# Scaling inhibition down ("loss of inhibition") produces high-rate, bursty population activity, used here as a *seizure-like* state.
# A ChR2-like depolarising drive is applied to the inhibitory cells only, for 1 s.

# %%
from brian2 import *
prefs.codegen.target = "numpy"

def run_ei(inh_scale=1.0, light_win=None, L_mV=0.0, T=3.0, seed_=1, NE=800, NI=200):
    start_scope(); seed(seed_); np.random.seed(seed_)
    taum, taue, taui = 20 * ms, 5 * ms, 10 * ms
    Vt, Vr, El = -50 * mV, -60 * mV, -49 * mV
    we, wi = 1.62 * mV, -9 * mV * inh_scale
    tau_opto = 3 * ms
    nsteps = int(T * 1000)
    arr = np.zeros(nsteps)
    if light_win is not None:
        arr[int(light_win[0] * 1000):int(light_win[1] * 1000)] = 1.0
    light = TimedArray(arr, dt=1 * ms)
    eqs = """
    dv/dt = (ge + gi - (v - El) + opto)/taum : volt (unless refractory)
    dge/dt = -ge/taue : volt
    dgi/dt = -gi/taui : volt
    dopto/dt = (light(t)*L_amp - opto)/tau_opto : volt
    L_amp : volt
    """
    E = NeuronGroup(NE, eqs, threshold="v>Vt", reset="v=Vr", refractory=5 * ms, method="euler")
    I = NeuronGroup(NI, eqs, threshold="v>Vt", reset="v=Vr", refractory=5 * ms, method="euler")
    E.v = "Vr + rand()*(Vt-Vr)"; I.v = "Vr + rand()*(Vt-Vr)"
    E.L_amp = 0 * mV; I.L_amp = L_mV * mV           # light reaches inhibitory (ChR2-expressing) cells only
    p = 80 / (NE + NI)
    Cee = Synapses(E, E, on_pre="ge+=we"); Cee.connect(p=p)
    Cei = Synapses(E, I, on_pre="ge+=we"); Cei.connect(p=p)
    Cie = Synapses(I, E, on_pre="gi+=wi"); Cie.connect(p=p)
    Cii = Synapses(I, I, on_pre="gi+=wi"); Cii.connect(p=p)
    sE = SpikeMonitor(E)
    run(T * second)
    return np.array(sE.t / second), np.array(sE.i)

def pop_stats(spt, a, b, N=800, bin_s=0.005):
    bins = np.arange(a, b + 1e-9, bin_s)
    h, _ = np.histogram(spt, bins); r = h / (N * bin_s)
    return r.mean(), r.std() / max(r.mean(), 1e-9), bins[:-1], r

# %%
conds = [("Normal inhibition", dict(inh_scale=1.0)),
         ("Reduced inhibition (x0.4): seizure-like", dict(inh_scale=0.4)),
         ("Reduced inhibition + light on inhibitory cells (1-2 s)", dict(inh_scale=0.4, light_win=(1.0, 2.0), L_mV=2.0))]
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
summary.append("MODULE 3 (E/I network)")
for a, (title, kw) in zip(ax, conds):
    spt, spi = run_ei(**kw)
    m, cv, tb, r = pop_stats(spt, 0.4, 3.0)
    a.plot(tb, r, lw=0.8); a.set_title(title, loc="left", fontsize=9); a.set_ylabel("E rate (Hz)")
    if "light_win" in kw: a.axvspan(*kw["light_win"], color="gold", alpha=0.3)
    summary.append(f"{title}: mean E rate {m:.1f} Hz, population-rate CV {cv:.2f}")
ax[-1].set_xlabel("Time (s)")
plt.tight_layout(); plt.savefig("figures/fig3_seizure_and_light.png", dpi=200); plt.close()

# %%
# Dose-response: light strength vs E-cell rate and burstiness inside the light window (reduced-inhibition network)
Ls = [0, 0.5, 1, 1.5, 2, 4, 8]
rates, cvs = [], []
for L in Ls:
    spt, _ = run_ei(inh_scale=0.4, light_win=(1.0, 2.0), L_mV=L)
    m, cv, _, _ = pop_stats(spt, 1.1, 2.0); rates.append(m); cvs.append(cv)
spt0, _ = run_ei(inh_scale=1.0)
base_rate, base_cv, _, _ = pop_stats(spt0, 1.1, 2.0)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].plot(Ls, rates, "o-"); ax[0].axhline(base_rate, ls="--", c="gray", label="normal network"); ax[0].legend(fontsize=8)
ax[0].set_xlabel("Light-driven depolarisation of inhibitory cells (mV)"); ax[0].set_ylabel("E rate during light (Hz)")
ax[1].plot(Ls, cvs, "o-"); ax[1].axhline(base_cv, ls="--", c="gray")
ax[1].set_xlabel("Light-driven depolarisation of inhibitory cells (mV)"); ax[1].set_ylabel("Population-rate CV (burstiness)")
plt.tight_layout(); plt.savefig("figures/fig4_light_dose_response.png", dpi=200); plt.close()
summary.append("Dose-response (light mV: E rate Hz / CV): " + ", ".join(f"{L}: {r:.1f}/{c:.2f}" for L, r, c in zip(Ls, rates, cvs)))
summary.append(f"Normal network in same window: {base_rate:.1f} Hz / CV {base_cv:.2f}")

# %%
open("results_summary.txt", "w").write("\n".join(summary))
print("\n".join(summary))
