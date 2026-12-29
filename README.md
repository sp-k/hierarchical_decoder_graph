# Simulations for "Hierarchical Decoding of Stabilizer Codes via Graph-State Structure"

## Layout
| Path | Content |
|---|---|
| `qec.py`, `fastdec.py`, `hier.c`, `dec2.c` | decoders (graph frame, CSS, branch and bound, MIP via HiGHS) |
| `codes.py`, `colorcode.py`, `codes/` | code constructions; the two-input graph codes of Appendix A |
| `find_codes.py` | regenerates `codes/code_8_2_3.npz` and `codes/code_10_2_4.npz` |
| `common.py` | shared settings (distances, error rates, shots, seeds, paths) |
| `run_small.py`, `time_small.py` | Figs. 1 and 2, Table II |
| `run_topological.py`, `time_topological.py` | Figs. 3 and 4, Tables IV and V |
| `make_subfigures.py` | one PDF per panel in `subfigures/` |
| `make_figures.py` | assembles `figures/fig_*.pdf` from `subfigures/` |
| `results/` | all simulation output (JSON) |

## Requirements
Python 3.10+, `numpy`, `scipy`, `highspy`, `ldpc` (v2), `matplotlib`, `pypdf`, and `gcc`.

## Running
```sh
./build.sh                                # compile libhier.so and libdec2.so (-O3 -mpopcnt)
python find_codes.py                      # optional: regenerate codes/*.npz (about 15 s)
python run_small.py                       # results/small_<code>.json
python run_topological.py surface         # results/surface_d<d>.json, d = 3,5,7,9
python run_topological.py color           # results/color_d<d>.json
python time_small.py                      # results/time_small.json
python time_topological.py surface        # results/time_surface.json
python time_topological.py color          # results/time_color.json
python make_subfigures.py                 # subfigures/*.pdf
python make_figures.py                    # figures/fig_graph_codes.pdf, fig_stab_codes.pdf,
                                          #         fig_surface.pdf, fig_color.pdf
```
`run_topological.py` accepts a list of distances (e.g. `surface 5,7`), so the distances can
run in parallel. All decoders in one run see identical samples (seed `200+d` for surface
codes, `300+d` for color codes). Run the timing scripts on an otherwise idle machine.

## Settings (as in the paper)
- Two-input graph codes: [[8,2,3]] by random search (seed 2), [[10,2,4]] by simulated
  annealing (seed 4). Both searches are deterministic and reproduce the files in `codes/`.
- Small codes: depolarizing noise, p = 0.02, ..., 0.30, 20000 samples per p; levels 0-3, exact and MIP.
- Surface and color codes: bit-flip noise, p = 0.04, ..., 0.16, 4000 samples per p
  (all decoders, including MIP, on the same samples); l_max = 2, 4, 6, exact, MIP, union-find
  (peeling for surface, inversion for color codes), BP+OSD (product-sum, n iterations, OSD-CS order 7).
- Timing: p = 0.06 and 0.10, 1000 syndromes per point (300 for MIP), one core. Every decoder
  is called from Python once per syndrome; for ours, `decode_one` passes only the syndrome to C.
  Our C code is compiled with portable flags (`-O3 -mpopcnt`, no `-march=native`); HiGHS is the
  standard prebuilt `highspy` package.
