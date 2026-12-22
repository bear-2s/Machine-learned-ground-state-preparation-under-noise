"""Evaluate one trained single-qubit RNN on the fixed test set (paper Sec. III.A, Figs. 4-5).

What it does:
  1. Reads config.json of a run made by single_qubit_training.py (ancilla setting and seed) and restores
     the run's latest checkpoint into a fresh copy of the same model (the 5 LSTMs of the training script,
     which is imported unchanged; its circuits, measurement and loss are reused as well).
  2. Runs the 5-step recurrence (Fig. 3) on each of the 100 test cases in
     benchmarks/single_qubit_benchmark_100_mixed.npz: a fixed Hamiltonian H = h_x X + h_y Y + h_z Z
     (Eq. 10) and a fixed mixed initial state rho_0 (Eq. 1, 5 pure states). The test cases are the same
     for every run and every setting; the file is checked against its SHA-256 before use.
  3. Ancilla outcomes at steps 1-4 are sampled from their Born probabilities, as in training, but from a
     separate generator with seed = training seed + 50,000, created once and used for the 100 cases in
     file order (case 1 step 1 first ancilla, ..., case 100 step 4 last ancilla). A given run therefore
     always gives the same evaluation.
  4. For every case it records the system state after every step, its Bloch vector, its fidelity with the
     exact ground state of H, the gate angles, the ancilla outcomes and the final loss Tr(rho_5 H) - E_0
     (Eq. 9).

Usage:
  python evaluate_single_qubit.py --output-dir output_both_measured_seed2026113127

Options:
  --output-dir DIR    folder of a run made by single_qubit_training.py (required)
  --benchmark FILE    test set (default: benchmarks/single_qubit_benchmark_100_mixed.npz next to this script)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

# TensorFlow's oneDNN kernels add float32 numbers in a different order (the LSTMs run in float32), which moves
# the gate angles by about 1e-7. TensorFlow turns them on by default only on x86 CPUs with AVX-512 VNNI,
# AVX-512 BF16 or AMX; the paper's runs (NERSC Perlmutter, AMD EPYC 7763) ran without them, and the paper's
# evaluation numbers are reproduced exactly only without them. Must be set before TensorFlow is imported.
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np

import single_qubit_training as training   # sets the one-thread environment before TensorFlow starts

import tensorflow as tf  # noqa: E402

BENCHMARK = Path(__file__).resolve().parent / "benchmarks" / "single_qubit_benchmark_100_mixed.npz"
BENCHMARK_SHA256 = "1fdd494333edbc002b2ee62c7003cdf92f4302c3728cf56b74c429cfbabcc3b2"
EVALUATION_SEED_OFFSET = 50_000            # outcome generator seed = training seed + 50,000
FINAL_TRAINING_WINDOW = 1_000              # final training loss = mean loss of the last 1,000 updates
PAULI_XYZ = np.stack([training.PAULI["X"], training.PAULI["Y"], training.PAULI["Z"]])


# ---------------------------------------------------------------------------------------------------
# Test set, ground states, Bloch vectors
# ---------------------------------------------------------------------------------------------------
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_benchmark(path=BENCHMARK):
    """The 100 test cases; refuses a file whose SHA-256 differs from the paper's test set."""
    if sha256(path) != BENCHMARK_SHA256:
        raise SystemExit(f"{path}: SHA-256 differs from the paper's test set")
    data = np.load(path)
    return {key: data[key] for key in data.files}


def ground_states(coefficients):
    """Ground state g of H = h_x X + h_y Y + h_z Z for every row of coefficients, by exact diagonalization."""
    _, vectors = np.linalg.eigh(np.einsum("nk,kij->nij", coefficients, PAULI_XYZ))
    return vectors[:, :, 0]


def bloch_vectors(states):
    """(<X>, <Y>, <Z>) = (Tr(rho X), Tr(rho Y), Tr(rho Z)) of every 2x2 density matrix."""
    return np.real(np.einsum("...ij,kji->...k", states, PAULI_XYZ))


# ---------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------
def trajectory(lstms, initial_state, coefficients, measured_wires, rng):
    """training.prepare_state, also returning the angles, outcomes and system state of every step.

    The LSTMs run in inference mode (training=False); they have no dropout, so this gives the same
    numbers as in training.
    """
    state = tf.reshape(initial_state, [2, 2])
    coefficients = tf.reshape(tf.cast(coefficients, tf.float64), [1, 3])
    feedback = tf.zeros([1, len(measured_wires)], dtype=tf.float64)
    h = c = None
    angles, outcomes, states = [], [], []
    for t, lstm in enumerate(lstms):
        rnn_input = coefficients if t == 0 else tf.concat([feedback, coefficients], axis=1)
        rnn_input = tf.reshape(rnn_input, [1, 1, -1])
        if t == 0:
            h, _, c = lstm(rnn_input, training=False)
        else:
            h, _, c = lstm(rnn_input, initial_state=[h, c], training=False)
        theta = tf.reshape(h, [training.N_ANGLES]) * training.ANGLE_SCALE
        angles.append(tf.cast(theta, tf.float64))
        if t < training.TIME_STEPS - 1:
            full_state = training.step_circuit(state, theta)
            state, feedback = training.measure_and_trace_ancillas(full_state, measured_wires, rng)
            outcomes.append(tf.reshape(feedback, [len(measured_wires)]))
        else:
            state = training.final_step_circuit(state, theta)
        states.append(tf.reshape(state, [2, 2]))
    return tf.stack(angles), tf.stack(outcomes), tf.stack(states)


def evaluate(lstms, measured_wires, evaluation_seed, benchmark):
    """Run every test case through the RNN; returns the arrays saved in evaluation.npz.

    One outcome generator, seeded with evaluation_seed, serves all cases in file order.
    """
    rng = tf.random.Generator.from_seed(evaluation_seed)
    run = tf.function(lambda rho, h: trajectory(lstms, rho, h, measured_wires, rng))
    initial_states, coefficients = benchmark["initial_states"], benchmark["coefficients"]
    states, angles, feedback = [], [], []
    for n in range(len(coefficients)):
        a, f, s = run(tf.constant(initial_states[n]), tf.constant(coefficients[n]))
        states.append(np.concatenate([initial_states[n][None], s.numpy()]))
        angles.append(a.numpy())
        feedback.append(f.numpy())
    states, angles, feedback = np.array(states), np.array(angles), np.array(feedback)
    ground = ground_states(coefficients)
    fidelity = np.real(np.einsum("ni,ntij,nj->nt", ground.conj(), states, ground))
    final_loss = np.array([float(training.loss_and_fidelity(tf.constant(states[n, -1]),
                                                            tf.constant(coefficients[n]))[0])
                           for n in range(len(coefficients))])
    return {"initial_states": initial_states, "coefficients": coefficients, "states": states,
            "bloch": bloch_vectors(states), "fidelity_by_step": fidelity, "angles": angles, "feedback": feedback,
            "final_loss": final_loss, "ground_states": ground}


def summarize(arrays):
    """Summary numbers of one evaluation; stops if a prepared state is not a valid density matrix."""
    states, fidelity = arrays["states"], arrays["fidelity_by_step"]
    eigenvalues = np.linalg.eigvalsh(states)
    trace_error = float(np.abs(np.trace(states, axis1=2, axis2=3) - 1).max())
    # the last step (ancillas traced out) leaves a trace error of about 2e-7; 1e-5 catches real failures
    if trace_error > 1e-5 or eigenvalues.min() < -1e-5 or not np.all(np.isfinite(fidelity)):
        raise RuntimeError("invalid prepared density matrices")
    final = fidelity[:, -1]
    return {"rows": int(len(final)),
            "mean_final_fidelity": float(final.mean()), "min_final_fidelity": float(final.min()),
            "mean_fidelity_by_step": fidelity.mean(axis=0).tolist(),
            "mean_final_loss": float(arrays["final_loss"].mean()),
            "max_abs_angle": float(np.abs(arrays["angles"]).max()),
            "density_checks": {"max_trace_error": trace_error, "min_eigenvalue": float(eigenvalues.min())}}


# ---------------------------------------------------------------------------------------------------
# Main: restore the run's latest checkpoint, evaluate, save
# ---------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, help="run folder made by single_qubit_training.py")
    parser.add_argument("--benchmark", default=str(BENCHMARK))
    args = parser.parse_args()

    output = Path(args.output_dir)
    config = json.loads((output / "config.json").read_text())
    ancillas, seed = config["ancillas"], config["seed"]

    # The same objects, under the same names, as the training script's checkpoint.
    run = training.Training(ancillas, seed)
    update = tf.Variable(0, dtype=tf.int64)
    elapsed = tf.Variable(0.0, dtype=tf.float64)
    checkpoint = tf.train.Checkpoint(lstms=run.lstms, optimizer=run.optimizer, rng=run.rng,
                                     mixture_rng=run.mixture_rng, update=update, elapsed=elapsed)
    latest = tf.train.latest_checkpoint(str(output / "checkpoints"))
    if latest is None:
        raise SystemExit(f"no checkpoint in {output / 'checkpoints'}")
    checkpoint.restore(latest).assert_consumed()
    updates = int(update.numpy())

    evaluation_seed = seed + EVALUATION_SEED_OFFSET
    print(f"{ancillas}, seed {seed}, checkpoint {latest} ({updates} updates); "
          f"outcome seed {evaluation_seed}", flush=True)
    arrays = evaluate(run.lstms, run.measured_wires, evaluation_seed, load_benchmark(args.benchmark))
    np.savez(output / "evaluation.npz", **arrays)

    losses = np.load(output / "history.npz")["loss"][:updates]
    summary = {"ancillas": ancillas, "seed": seed, "worker": config.get("worker"), "checkpoint": latest,
               "training_updates": updates, "evaluation_seed": evaluation_seed,
               "benchmark_sha256": sha256(args.benchmark), **summarize(arrays),
               "final_training_loss": float(np.mean(losses[-FINAL_TRAINING_WINDOW:])) if len(losses) else None}
    (output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"mean fidelity after steps 0-5: "
          f"{', '.join(f'{x:.4f}' for x in summary['mean_fidelity_by_step'])}; "
          f"mean final loss {summary['mean_final_loss']:.6f}; lowest final fidelity "
          f"{summary['min_final_fidelity']:.4f}", flush=True)
    print(f"saved {output / 'evaluation.npz'} and {output / 'evaluation_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
