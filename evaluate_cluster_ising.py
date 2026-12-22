"""Evaluate one trained cluster-Ising RNN on the fixed benchmark (paper Sec. III.C, Fig. 7).

It reads a run folder written by cluster_ising_training.py, restores the latest checkpoint and runs the
trained RNN, without any further training, on a fixed test set:
  - 100 mixed four-qubit initial states rho_0 (benchmarks/cluster_ising_benchmark_100_universal_mixed.npz;
    each a random mixture of K random pure states, K uniform in 1..16, drawn like the training inputs),
  - each at lambda = 0, 0.1, ..., 1.0 (11 values), i.e. 1100 runs of the 5-step recurrence (Fig. 3).
Every run reports the loss Tr(rho_5 H) - E_0 (Eq. 9, as in training) and the ground state fidelity
<g|rho_t|g> after every step t = 0 (the input) to 5. The ancilla outcomes at steps 1-4 are sampled from their
Born probabilities with one random generator, seeded with the training seed + 50,000 and created once: it
runs through lambda = 0 (states 1-100), then lambda = 0.1 (states 1-100), and so on, two draws (A1, then
A2) per measured step. The same run therefore always gives the same outcomes and numbers.

Usage:
  python evaluate_cluster_ising.py --output-dir output_seed2026122896

Options:
  --output-dir DIR         a run folder made by cluster_ising_training.py (with config.json and checkpoints/);
                           evaluation.npz and evaluation_summary.json are written into it
"""
import os

# The numerical setup of the paper's evaluation (NERSC Perlmutter, AMD EPYC CPUs without AVX-512), so the
# numbers come out bit for bit the same on other x86 CPUs. Both must be set before TensorFlow and NumPy load:
#  - TensorFlow's oneDNN kernels off. TensorFlow 2.13 turns them on by default only on CPUs with AVX-512
#    features; there they round the float32 LSTM arithmetic differently (gate angles differ by ~1e-6).
#  - NumPy's OpenBLAS uses its AMD Zen kernels; others change the last digits of the exact diagonalization.
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OPENBLAS_CORETYPE"] = "Zen"

import cluster_ising_training as training   # sets the one-thread environment before TensorFlow loads

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------
BENCHMARK = Path(__file__).resolve().parent / "benchmarks" / "cluster_ising_benchmark_100_universal_mixed.npz"
BENCHMARK_SHA256 = "96c60df82a429a97b9a1fa420c7b0ed4d2ae82ad17a935b835d64eaf9f1c60a9"
BENCHMARK_STATES = 100
LAMBDA_VALUES = tuple(round(0.1 * k, 1) for k in range(11))     # 0, 0.1, ..., 1.0
EVALUATION_SEED_OFFSET = 50_000      # evaluation seed = training seed + 50,000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_benchmark(states=BENCHMARK_STATES):
    """The fixed test inputs rho_0, [states, 16, 16]; the file is checked against its recorded hash."""
    if sha256(BENCHMARK) != BENCHMARK_SHA256:
        raise RuntimeError(f"{BENCHMARK} does not match its recorded sha256")
    return np.load(BENCHMARK)["initial_states"][:states]


def ground_state(lam):
    """Ground state |g>, ground energy E_0 and gap E_1 - E_0 of H(lambda), by exact diagonalization."""
    values, vectors = np.linalg.eigh(training.CLUSTER_TERM + lam * training.YY_TERM)
    return vectors[:, 0], float(values[0]), float(values[1] - values[0])


# ---------------------------------------------------------------------------------------------------
# One run of the trained RNN, recording every step
# ---------------------------------------------------------------------------------------------------
def prepare_state_recorded(lstms, initial_state, lam, rng):
    """training.prepare_state, also returning the angles, ancilla outcomes and system state of every step."""
    state = tf.reshape(initial_state, [16, 16])
    lam = tf.reshape(lam, [1, 1])
    feedback = tf.zeros([1, len(training.ANCILLAS)], dtype=tf.float64)
    h = c = None
    angles, feedbacks, states = [], [], []
    for t, lstm in enumerate(lstms):
        rnn_input = lam if t == 0 else tf.concat([feedback, lam], axis=1)
        rnn_input = tf.reshape(rnn_input, [1, 1, -1])
        if t == 0:
            h, _, c = lstm(rnn_input, training=False)
        else:
            h, _, c = lstm(rnn_input, initial_state=[h, c], training=False)
        theta = tf.reshape(h, [training.N_ANGLES]) * training.ANGLE_SCALE
        angles.append(tf.cast(theta, tf.float64))
        if t < training.TIME_STEPS - 1:
            full_state = training.step_circuit(state, theta)
            state, feedback = training.measure_and_trace_ancillas(full_state, rng)
            feedbacks.append(tf.reshape(feedback, [len(training.ANCILLAS)]))
        else:
            state = training.final_step_circuit(state, theta)
        states.append(tf.reshape(state, [16, 16]))
    return state, tf.stack(angles), tf.stack(feedbacks), tf.stack(states)


# ---------------------------------------------------------------------------------------------------
# Evaluation on the benchmark
# ---------------------------------------------------------------------------------------------------
def evaluate(run, evaluation_seed, states_count=BENCHMARK_STATES, lambdas=LAMBDA_VALUES):
    """Run the RNN of run (a training.Training, weights already set) on every benchmark input and lambda.

    Returns (arrays, summary): arrays holds the per-run rows saved in evaluation.npz; summary holds the
    per-lambda statistics and density checks saved in evaluation_summary.json.
    """
    rng = tf.random.Generator.from_seed(evaluation_seed)     # one generator for all 1100 runs
    inputs = load_benchmark(states_count)
    run_once = tf.function(lambda rho, lam: prepare_state_recorded(run.lstms, rho, lam, rng))
    rows = {"lam": [], "state_index": [], "angles": [], "feedback": [], "loss": [], "fidelity_by_step": []}
    per_lambda, trace_errors, minimum_eigenvalue = [], [], 1.0
    for lam in lambdas:
        ground, ground_energy, gap = ground_state(lam)
        fidelities, losses = [], []
        for index in range(states_count):
            final, angles, feedback, states = run_once(tf.constant(inputs[index]),
                                                       tf.constant([[lam]], dtype=tf.float64))
            all_states = np.concatenate([inputs[index][None], states.numpy()])    # rho_0, rho_1, ..., rho_5
            fidelity_by_step = np.real(np.einsum("i,tij,j->t", ground.conj(), all_states, ground))
            loss = float(training.loss_and_fidelity(final, tf.constant(lam, dtype=tf.float64))[0])
            trace_errors.append(float(np.abs(np.trace(states.numpy(), axis1=1, axis2=2) - 1).max()))
            minimum_eigenvalue = min(minimum_eigenvalue, float(np.linalg.eigvalsh(states.numpy()).min()))
            for key, value in (("lam", lam), ("state_index", index), ("angles", angles.numpy()),
                               ("feedback", feedback.numpy()), ("loss", loss),
                               ("fidelity_by_step", fidelity_by_step)):
                rows[key].append(value)
            fidelities.append(fidelity_by_step[-1])
            losses.append(loss)
        fidelities = np.array(fidelities)
        per_lambda.append({"lambda": lam, "ground_energy": ground_energy, "gap": gap, "states": states_count,
                           "mean_loss": float(np.mean(losses)), "mean_fidelity": float(fidelities.mean()),
                           "se_fidelity": (float(fidelities.std(ddof=1) / np.sqrt(states_count))
                                           if states_count > 1 else None),
                           "min_fidelity": float(fidelities.min())})
        print(f"lambda {lam:.1f}: mean loss {per_lambda[-1]['mean_loss']:.6f}, "
              f"mean fidelity {per_lambda[-1]['mean_fidelity']:.6f}", flush=True)
    arrays = {key: np.array(value) for key, value in rows.items()}
    summary = {"evaluation_seed": evaluation_seed, "benchmark_sha256": sha256(BENCHMARK),
               "per_lambda": per_lambda, "note": "one RNN: SE is over the benchmark states",
               "max_abs_angle": float(np.abs(arrays["angles"]).max()),
               "density_checks": {"max_trace_error": max(trace_errors), "min_eigenvalue": minimum_eigenvalue}}
    return arrays, summary


# ---------------------------------------------------------------------------------------------------
# Main: restore the run's latest checkpoint, evaluate, save
# ---------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, help="run folder made by cluster_ising_training.py")
    args = parser.parse_args()

    output = Path(args.output_dir)
    config = json.loads((output / "config.json").read_text())
    seed = config["seed"]
    latest = tf.train.latest_checkpoint(str(output / "checkpoints"))
    if latest is None:
        raise SystemExit(f"no checkpoint in {output / 'checkpoints'}")

    # A fresh model with the same checkpoint layout as cluster_ising_training.py, then the trained weights.
    run = training.Training(seed)
    update = tf.Variable(0, dtype=tf.int64)
    elapsed = tf.Variable(0.0, dtype=tf.float64)
    checkpoint = tf.train.Checkpoint(lstms=run.lstms, optimizer=run.optimizer, rng=run.rng,
                                     mixture_rng=run.mixture_rng, update=update, elapsed=elapsed)
    checkpoint.restore(latest).assert_consumed()
    evaluation_seed = seed + EVALUATION_SEED_OFFSET
    print(f"cluster-Ising evaluation, seed {seed}, checkpoint {Path(latest).name} "
          f"({int(update.numpy())} updates), evaluation seed {evaluation_seed}", flush=True)

    arrays, summary = evaluate(run, evaluation_seed)
    np.savez_compressed(output / "evaluation.npz", **arrays)
    summary = {"seed": seed, "worker": config.get("worker"), "checkpoint": Path(latest).name,
               "training_updates": int(update.numpy()), **summary}
    (output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved {output / 'evaluation.npz'} and {output / 'evaluation_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
