"""Evaluate one RNN trained by noisy_training.py on the paper's fixed two-qubit test set (Secs. III.B and III.D).

What it does:
  1. Rebuilds the run from its folder (config.json: ancilla setting, noise scale, seed) and restores the latest
     checkpoint of noisy_training.py, which is imported unchanged.
  2. Runs every row of the common test set benchmarks/two_qubit_benchmark_1000.npz (500 pure and 500 mixed
     initial states, each with its own random Hamiltonian; the paper reports the 500 mixed rows) through the same
     5-step recurrence and noisy circuits as in training. The measurement outcomes come from one random generator
     started from the evaluation seed (training seed + 50,000) and used row after row, as in the paper's runs.
  3. Computes, for every row, the energy Tr(rho H), the exact ground energy E_0 and ground state |g>, the loss
     Tr(rho H) - E_0, the fidelity <g|rho|g> and the largest fidelity any product state can reach.
  4. Saves evaluation.npz (one entry per row) and evaluation_summary.json (means over all, pure and mixed rows).

With --eval-noise-scale S the circuits use noise scale S instead of the training noise scale; this is the
cross-noise test of Fig. 9 (an RNN trained at one noise scale, evaluated at another).

Usage:
  python evaluate_noisy.py --output-dir output_both_measured_s1_seed2326872118
  python evaluate_noisy.py --output-dir output_both_measured_s1_seed2326872118 --eval-noise-scale 0

Options:
  --output-dir DIR        folder of a run of noisy_training.py (required); results are written there
  --eval-noise-scale S    evaluate at noise scale S (0, 1, 4 or 10; default: the training noise scale)
  --benchmark FILE        test set (default benchmarks/two_qubit_benchmark_1000.npz next to this script)
"""
import argparse
import hashlib
import json
from pathlib import Path

import noisy_training as nt          # sets the thread environment and imports TensorFlow and PennyLane

import numpy as np
import tensorflow as tf

EVALUATION_SEED_OFFSET = 50_000      # evaluation outcome seed = training seed + 50,000
BENCHMARK = Path(__file__).resolve().parent / "benchmarks" / "two_qubit_benchmark_1000.npz"
BENCHMARK_SHA256 = "bb6a801949679220d121c3008b82c37f5b0a9ab8c54e6e66816bf80486698e39"


def load_benchmark(path=BENCHMARK):
    """The fixed test set: initial_states [N, 4, 4], random_coefficients [N, 15], kinds [N] (1 pure, 0 mixed)."""
    path = Path(path)
    if path == BENCHMARK and hashlib.sha256(path.read_bytes()).hexdigest() != BENCHMARK_SHA256:
        raise RuntimeError(f"{path} is not the paper's test set")
    with np.load(path) as data:
        return {name: np.array(data[name]) for name in data.files}


def prepare_state_recorded(lstms, initial_state, coefficients, measured_wires, rng):
    """nt.prepare_state, also returning the gate angles [5, 13] and the outcomes [4, n] of every step."""
    state = tf.reshape(initial_state, [4, 4])
    coefficients = tf.reshape(coefficients, [1, 15])
    feedback = tf.zeros([1, len(measured_wires)], dtype=tf.float64)
    h = c = None
    angles, outcomes = [], []
    for t, lstm in enumerate(lstms):
        rnn_input = coefficients if t == 0 else tf.concat([feedback, coefficients], axis=1)
        rnn_input = tf.reshape(rnn_input, [1, 1, -1])
        if t == 0:
            h, _, c = lstm(rnn_input, training=False)
        else:
            h, _, c = lstm(rnn_input, initial_state=[h, c], training=False)
        theta = tf.reshape(h, [nt.N_ANGLES]) * nt.ANGLE_SCALE
        angles.append(tf.cast(theta, tf.float64))
        if t < nt.TIME_STEPS - 1:
            full_state = nt.step_circuit(state, theta)
            state, feedback = nt.measure_and_trace_ancillas(full_state, measured_wires, rng)
            outcomes.append(tf.reshape(feedback, [len(measured_wires)]))
        else:
            state = nt.final_step_circuit(state, theta)
    return state, tf.stack(angles), tf.stack(outcomes)


def row_metrics(states, coefficients):
    """Energy, exact ground energy and state, loss, fidelity and product-state ceiling of every row (numpy)."""
    hamiltonians = np.einsum("nk,kij->nij", np.asarray(coefficients, dtype=float), nt.PAULI_BASIS.numpy())
    energy = np.real(np.einsum("nij,nji->n", states, hamiltonians))
    values, vectors = np.linalg.eigh(hamiltonians)
    ground_energy, ground = values[:, 0], vectors[:, :, 0]
    fidelity = np.real(np.einsum("ni,nij,nj->n", ground.conj(), states, ground))
    # Largest fidelity of a product state with |g>: the square of its largest Schmidt coefficient.
    ceiling = np.linalg.svd(ground.reshape(-1, 2, 2), compute_uv=False)[:, 0] ** 2
    return {"loss": energy - ground_energy, "energy": energy, "ground_energy": ground_energy,
            "fidelity": fidelity, "product_state_ceiling": ceiling}


def summarize(metrics, kinds):
    """Means over all rows, the pure rows and the mixed rows."""
    summary = {}
    for label, mask in {"all": np.ones(len(kinds), dtype=bool), "pure": kinds == 1, "mixed": kinds == 0}.items():
        fidelity, ceiling = metrics["fidelity"][mask], metrics["product_state_ceiling"][mask]
        summary[label] = {
            "count": int(mask.sum()),
            **{name: float(np.mean(metrics[name][mask])) for name in ("fidelity", "loss", "energy")},
            "median_fidelity": float(np.median(fidelity)),
            "fraction_fidelity_at_least_0.99": float(np.mean(fidelity >= 0.99)),
            "mean_product_state_ceiling": float(np.mean(ceiling)),
            "fraction_fidelity_above_product_ceiling": float(np.mean(fidelity > ceiling + 1e-9)),
        }
    return summary


def evaluate(run, evaluation_seed, data):
    """Evaluate the LSTMs of run (an nt.Training) on every test row at the noise scale set in nt.

    Returns the per-row arrays and the summary. The outcome generator restarts from evaluation_seed and is then
    used row after row.
    """
    run.rng.reset_from_seed(evaluation_seed)

    @tf.function(input_signature=[tf.TensorSpec([4, 4], tf.complex128), tf.TensorSpec([15], tf.float64)])
    def evaluate_row(initial_state, coefficients):
        return prepare_state_recorded(run.lstms, initial_state, coefficients, run.measured_wires, run.rng)

    states, angles, outcomes = [], [], []
    for initial_state, coefficients in zip(data["initial_states"], data["random_coefficients"]):
        state, row_angles, row_outcomes = evaluate_row(tf.constant(initial_state, tf.complex128),
                                                       tf.constant(coefficients, tf.float64))
        states.append(state.numpy())
        angles.append(row_angles.numpy())
        outcomes.append(row_outcomes.numpy())
    states = np.stack(states)
    checks = {"trace_error": float(np.max(np.abs(np.trace(states, axis1=1, axis2=2) - 1))),
              "hermitian_error": float(np.max(np.abs(states - states.swapaxes(1, 2).conj()))),
              "minimum_eigenvalue": float(np.linalg.eigvalsh((states + states.swapaxes(1, 2).conj()) / 2).min())}
    if checks["trace_error"] > 5e-6 or checks["hermitian_error"] > 5e-6 or checks["minimum_eigenvalue"] < -5e-6:
        raise RuntimeError(f"invalid prepared density matrices: {checks}")
    metrics = row_metrics(states, data["random_coefficients"])
    arrays = {"initial_states": data["initial_states"], "coefficients": data["random_coefficients"],
              "kinds": data["kinds"], "prepared_states": states, "angles": np.stack(angles),
              "feedback": np.stack(outcomes), **metrics}
    return arrays, {"summary": summarize(metrics, data["kinds"]), "density_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-noise-scale", type=float, choices=nt.NOISE_SCALES, default=None)
    parser.add_argument("--benchmark", default=str(BENCHMARK))
    args = parser.parse_args()

    output = Path(args.output_dir)
    config = json.loads((output / "config.json").read_text())
    eval_scale = config["noise_scale"] if args.eval_noise_scale is None else args.eval_noise_scale
    nt.set_noise_scale(eval_scale)
    run = nt.Training(config["ancillas"], config["seed"])
    checkpoint = tf.train.Checkpoint(lstms=run.lstms)
    latest = tf.train.latest_checkpoint(str(output / "checkpoints"))
    if latest is None:
        raise SystemExit(f"no checkpoint in {output / 'checkpoints'}")
    checkpoint.restore(latest).expect_partial()
    evaluation_seed = config["seed"] + EVALUATION_SEED_OFFSET
    data = load_benchmark(args.benchmark)
    print(f"{config['ancillas']}, trained at noise scale {config['noise_scale']:g}, evaluated at {eval_scale:g}; "
          f"{len(data['kinds'])} test rows, outcome seed {evaluation_seed}", flush=True)
    arrays, results = evaluate(run, evaluation_seed, data)
    name = "evaluation" if eval_scale == config["noise_scale"] else f"evaluation_at_s{eval_scale:g}"
    np.savez_compressed(output / f"{name}.npz", **arrays)
    (output / f"{name}_summary.json").write_text(json.dumps({
        "checkpoint": latest, "ancillas": config["ancillas"], "seed": config["seed"],
        "train_noise_scale": config["noise_scale"], "eval_noise_scale": eval_scale,
        "evaluation_seed": evaluation_seed, **results}, indent=2))
    mixed = results["summary"]["mixed"]
    print(f"mixed rows: mean fidelity {mixed['fidelity']:.6f}, mean loss {mixed['loss']:.6f}; saved {name}.npz",
          flush=True)


if __name__ == "__main__":
    main()
