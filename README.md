# Virtual Brain Circuit Lab: Memory, Decision Speed & Optogenetic Seizure Control

Small, self-contained computational-neuroscience simulations in Python (Brian2, NumPy). All results are **model outputs, not measurements**.

> Code developed with AI assistance (Claude); I ran, modified and analysed all simulations.

## What is in this repository
| Folder / file | Content |
|---|---|
| `circuit_lab.ipynb` / `circuit_lab.py` | Three simulations: ring-attractor working memory, Go/NoGo decision model, E/I spiking network with optogenetic-style rescue |
| `ion_channel_block/` | Hodgkin-Huxley-type neuron with sodium/potassium channel block |
| `figures/` | Figures produced by `circuit_lab.py` |
| `results_summary.txt` | Numbers printed by `circuit_lab.py` |

## Questions
1. **Working memory (ring attractor):** how do noise and a distractor corrupt a remembered location?
2. **Decision speed (Go/NoGo model):** how do dopamine level and reward learning change reaction time and omissions?
3. **Epilepsy-like activity (E/I spiking network):** does loss of inhibition produce seizure-like bursting, and can a ChR2-like drive to inhibitory cells reduce it?

## Models and methods
- **Module 1.** 128-neuron ring rate model; excitation between nearby preferred angles and broad inhibition; a 0.3 s cue leaves a persistent activity bump. Noise level and a 0.3 s distractor (60 or 150 degrees from the cue) were varied; memory error = angular difference between the decoded bump and the cue at 4 s.
- **Module 2.** Noisy accumulator to threshold; drive = (1 + dopamine) x Go weight - (1 - dopamine) x NoGo weight. After each response a reward prediction error updates Go and NoGo weights. Abstract model, not spiking.
- **Module 3.** 800 excitatory + 200 inhibitory leaky integrate-and-fire neurons, random connectivity (Vogels-Abbott-style CUBA network, Brian2). "Seizure-like" = inhibition scaled to 0.4. Light = depolarising drive applied to inhibitory cells only, for 1 s.

## Results
- **Module 1.** Memory error from noise alone grew with noise (SD 8 degrees at sigma 0.3, 24 degrees at 1.0). A distractor 60 degrees away overwrote the memory even when weak (error about 42 degrees at strength 0.25, about 60 degrees at 1.0 and above). A distractor 150 degrees away needed more strength (9 degrees at 1.0, 78 degrees at 2.0, 150 degrees at 4.0).
- **Module 2.** With normal dopamine (0) mean reaction time fell from 0.28 s to 0.24 s over 200 trials. With dopamine -0.2 the model initially failed to respond on 89% of trials (RT 0.55 s when it did), but learning reduced omissions to 23% and RT to 0.36 s. At -0.3 and -0.4 it never responded, so it never learned.
- **Module 3.** Normal network: about 5.5 Hz with irregular population activity (CV 0.53). Reduced inhibition: about 15.6 Hz in repeated synchronous bursts (CV 2.48). A light-driven depolarisation of 1-1.5 mV in inhibitory cells brought the excitatory rate close to normal (7.9 and 3.9 Hz versus 5.6 Hz); 4 mV and above silenced excitatory cells almost completely (CV is unreliable when the rate is near zero).
- **Ion-channel module.** Partial sodium block raised rheobase while the maximum firing rate fell only slightly; potassium removal prevented repolarisation (see `ion_channel_block/`).

![working memory](figures/fig1_working_memory.png)
![seizure and light](figures/fig3_seizure_and_light.png)
![dose response](figures/fig4_light_dose_response.png)

## Interpretation
**Working memory.** Recurrent excitation between neurons with similar preferred angles and broader inhibition lets a brief cue leave a self-sustaining activity bump that stores the location. Noise makes the bump drift. A distractor close to the stored location can pull the bump towards it even when weak, whereas a distant one is resisted until it is strong.

**Dopamine and decision speed.** Dopamine tips the balance between response-promoting (Go) and response-suppressing (NoGo) pathways. Mild reduction slowed responses and caused omissions, but reward learning gradually strengthened Go weights. With larger reductions the model never responded, so it never received reward and never learned. This is a toy model, not a model of Parkinson's disease.

**Seizure-like activity and light.** Reducing inhibition changed irregular firing into repeated synchronous high-rate bursts, showing why inhibitory interneurons keep excitation stable. Depolarising only inhibitory cells suppressed the bursting while the light was on. There was a dose window: stronger light silenced excitatory cells almost entirely, so more stimulation is not always better.

## Limitations
Toy models with hand-chosen parameters; no fit to data. The ring model is a rate model, not spiking; the Go/NoGo model is abstract; the E/I network has only excitatory and inhibitory cell classes and no realistic seizure dynamics; ChR2 is represented by a simple depolarising drive. "Seizure-like" refers to synchronous high-rate bursting only. Not clinical.

## Run
```
pip install -r requirements.txt
python circuit_lab.py          # about 1-2 minutes; regenerates figures and results_summary.txt
cd ion_channel_block && python ion_channel_block.py
```
Random seeds are fixed, but numbers can differ slightly between machines and library versions.

## References
- Ben-Yishai R, Bar-Or RL, Sompolinsky H (1995). Theory of orientation tuning in visual cortex. PNAS 92:3844-3848.
- Compte A, et al. (2000). Synaptic mechanisms and network dynamics underlying spatial working memory in a cortical network model. Cereb Cortex 10:910-923.
- Albin RL, Young AB, Penney JB (1989). The functional anatomy of basal ganglia disorders. Trends Neurosci 12:366-375.
- Frank MJ (2005). Dynamic dopamine modulation in the basal ganglia. J Cogn Neurosci 17:51-72.
- Vogels TP, Abbott LF (2005). Signal propagation and logic gating in networks of integrate-and-fire neurons. J Neurosci 25:10786-10795.
- Boyden ES, et al. (2005). Millisecond-timescale, genetically targeted optical control of neural activity. Nat Neurosci 8:1263-1268.
- Hodgkin AL, Huxley AF (1952). J Physiol 117:500-544.
- Stimberg M, Brette R, Goodman DFM (2019). Brian 2, an intuitive and efficient neural simulator. eLife 8:e47314.
