# Ion-channel block in a Hodgkin-Huxley-type neuron (Brian2)

Single-compartment conductance-based neuron (Hodgkin-Huxley-type, Traub-Miles-style rate functions; not the original 1952 squid-axon parameters). Sodium (TTX-like) or potassium (TEA-like) conductance is scaled down and the effect on spiking is measured: voltage traces, f-I curves and rheobase.

## Run
```
pip install brian2 matplotlib numpy
python ion_channel_block.py
```
Outputs: `fig1_voltage_traces.png`, `fig2_fI_curves.png`, `results_summary.csv`.

## Results (from `results_summary.csv`)
- Partial sodium block raised rheobase (0.023 nA control, 0.047 at x0.3, 0.14 at x0.1) while the maximum firing rate fell only slightly (88 to 81 Hz); full block abolished spiking.
- Removing potassium conductance left rheobase unchanged but prevented repolarisation: one spike, then sustained depolarisation (about 1 Hz).

![traces](fig1_voltage_traces.png)
![f-I](fig2_fI_curves.png)

## Limitations
Single compartment, only Na/K/leak currents, no synapses. Scaling a conductance is a simplified stand-in for pharmacological block.

## References
- Hodgkin AL, Huxley AF (1952). J Physiol 117:500-544.
- Stimberg M, Brette R, Goodman DFM (2019). Brian 2, an intuitive and efficient neural simulator. eLife 8:e47314.
