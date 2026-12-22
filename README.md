# Machine-learned ground state preparation under noise

Source code for [arXiv:2502.06517](https://arxiv.org/abs/2502.06517): training and evaluation of the LSTM-based recurrent neural network for every study in the paper: single-qubit preparation, two-qubit preparation with and without noise, and four-qubit cluster-Ising preparation.

## Abstract

We present a recurrent neural network-based approach for ground state preparation utilizing mid-circuit measurement and feedback. Unlike previous methods that use machine learning solely as an optimizer, our approach dynamically adjusts quantum circuits based on real-time measurement outcomes and learns distinct preparation protocols for different Hamiltonians. With and without gate noise, measuring the ancillas and feeding back the outcomes yields higher ground state fidelity than tracing them out in two-qubit preparation, highlighting mid-circuit measurement as a resource for noise-resilient state preparation.

## Install

Python 3.9 with these exact versions:

```bash
pip install tensorflow==2.13.1 keras==2.13.1 pennylane==0.38.1 autoray==0.6.12 numpy==1.24.3 scipy==1.13.1 autograd==1.6.2
```

## Files

| Paper | Training | Evaluation |
|---|---|---|
| Sec. III.A, Figs. 4-5 (single qubit) | `single_qubit_training.py` | `evaluate_single_qubit.py` |
| Secs. III.B and III.D, Figs. 6, 8, 9 (two qubits, noise scale 0, 1, 4, 10) | `noisy_training.py` | `evaluate_noisy.py` |
| Sec. III.C, Fig. 7 (four-qubit cluster-Ising) | `cluster_ising_training.py` | `evaluate_cluster_ising.py` |

`benchmarks/` holds the fixed test sets used in the paper; the evaluation scripts read them.

## Run

Train one RNN, then evaluate it on the paper's test set (the evaluation reads the training folder and writes `evaluation.npz` and `evaluation_summary.json` into it):

```bash
python single_qubit_training.py --ancillas both_measured --output-dir run_single   # or a1_measured, both_traced
python evaluate_single_qubit.py --output-dir run_single
```

```bash
python noisy_training.py --ancillas both_measured --noise-scale 1 --output-dir run_noisy   # noise scale 0, 1, 4 or 10
python evaluate_noisy.py --output-dir run_noisy
python evaluate_noisy.py --output-dir run_noisy --eval-noise-scale 0   # Fig. 9: evaluate at another noise scale
```

```bash
python cluster_ising_training.py --output-dir run_cluster_ising
python evaluate_cluster_ising.py --output-dir run_cluster_ising
```

Each script lists all its options with `--help`.

## License

MIT
