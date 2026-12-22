"""Train one RNN to prepare two-qubit ground states under gate noise (paper Secs. III.B and III.D, Figs. 6, 8).

What one training update does (paper Secs. II and III.D):
  1. Draw a random two-qubit Hamiltonian H = sum_k c_k P_k (15 Pauli products, c_k uniform in [-1, 1))
     and a random mixed initial state rho_0 (a random mixture of 5 pure states, Eq. 1 and Fig. 1).
  2. Run t_max = 5 recurrent steps (Fig. 3). At step t, RNN_t (one LSTM cell) reads H and the ancilla
     outcomes of step t-1 and outputs the 13 gate angles of the step circuit (Fig. 2, Eq. 8).
     The circuit acts on D1, D2 (system) and fresh |0> ancillas A1, A2, with depolarizing noise after
     every gate (Eq. 14). At steps 1-4 the chosen ancillas are measured in Z and the outcomes (+1 or -1)
     go to the next RNN; then all ancillas are traced out. At step 5 the ancillas are traced out unread.
  3. Loss = Tr(rho_5 H) - E_0, the energy of the prepared state (Eq. 9) shifted by the exact ground
     energy E_0 so that its minimum is 0 (the shift does not change the gradient). One Adam update.

With --worker K it uses the seed of RNN K among the 32 RNNs trained per setting for the paper; a given
seed always gives the same random draws in the same order.

Usage (one RNN per run; the three ancilla settings are the three curves of Fig. 8):
  python noisy_training.py --ancillas both_measured   # A1 and A2 measured and fed back (default)
  python noisy_training.py --ancillas a1_measured     # A1 measured and fed back, A2 traced out unread
  python noisy_training.py --ancillas both_traced     # A1 and A2 traced out unread, no feedback

Options:
  --noise-scale S          noise scale s of the paper: 0 (no noise, Sec. III.B, Fig. 6), 1 (default), 4 or 10;
                           the gate depolarizing probabilities are s times 2.5e-4 (rotations) and 1.25e-3 (CRX)
  --worker K               seed of RNN K (0-31, default 0) of the 32 trained per setting for the paper
  --max-hours H            stop after H hours of cumulative training (default 48, as in the paper)
  --max-updates N          stop after N updates (for a short test, e.g. --max-updates 100)
  --print-every N          print loss and fidelity every N updates (default 1000)
  --checkpoint-minutes M   save a checkpoint every M minutes (default 5)
  --output-dir DIR         where config.json, history.npz and checkpoints go (default
                           output_<ancillas>_s<noise scale>_seed<seed>); rerunning the same run resumes from the last
                           checkpoint, and a different run in the same DIR is refused
"""
import os

# One CPU thread per run, no GPU (the paper's runs trained 32 RNNs in parallel, one per core).
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pennylane as qml
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config

# PennyLane 0.38.1's density-matrix simulator calls NumPy-style methods (such as .reshape) on TensorFlow
# tensors; this TensorFlow switch provides them.
np_config.enable_numpy_behavior()

# ---------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------
NOISE_SCALES = (0.0, 1.0, 4.0, 10.0) # the noise scales s of the paper (set with --noise-scale)
NOISE_SCALE = 1.0                    # s; set_noise_scale() changes it and the two probabilities below
P_ROTATION = 2.5e-4 * NOISE_SCALE    # depolarizing probability after each RX or RY
P_CRX = 1.25e-3 * NOISE_SCALE        # depolarizing probability on control and on target after each CRX
TIME_STEPS = 5                       # t_max
ANGLE_SCALE = 4.5                    # gate angle = LSTM output (in [-1, 1]) * 4.5
MIXTURE_COMPONENTS = 5               # pure states in each mixed initial state

D1, D2, A1, A2 = 0, 1, 2, 3          # wires: system qubits D1, D2; ancillas A1, A2
ANCILLAS = [A1, A2]
# Step circuit (paper Fig. 2): RX on every wire, RY on every wire, then these CRX gates, as (control, target).
CRX_GATES = [(D1, A1), (D2, A2), (D1, D2), (A1, D1), (A2, D1)]
N_ANGLES = 2 * 4 + len(CRX_GATES)    # 13 angles per step

# Which ancillas are measured and fed back (the three curves of Fig. 8); the others are traced out unread.
MEASURED_ANCILLAS = {"both_measured": [A1, A2], "a1_measured": [A1], "both_traced": []}

# Seeds used for the paper's runs: seed = base + 1009 * worker + 17, with a base for each setting.
# The paper's runs are numbered 1-12: ancilla setting (row) by noise scale 0, 1, 4, 10 (column).
SETTING_ROW = {"both_measured": 0, "a1_measured": 1, "both_traced": 2}
MIXTURE_SEED_OFFSET = 7_001_005      # the mixture weights and extra components use a second generator


def run_number(ancillas, noise_scale):
    """Number (1-12) of the paper's run for this ancilla setting and noise scale; 2, 6, 10 are the s = 1 runs."""
    return 4 * SETTING_ROW[ancillas] + NOISE_SCALES.index(float(noise_scale)) + 1


def paper_seed(ancillas, worker, noise_scale=1.0):
    base = 2_026_672_101 + 300_000_000 + 100_000 * run_number(ancillas, noise_scale)
    return base + 1009 * worker + 17


# ---------------------------------------------------------------------------------------------------
# Hamiltonian and measurement operators
# ---------------------------------------------------------------------------------------------------
PAULI = {"I": np.eye(2, dtype=np.complex128),
         "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
         "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
         "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128)}
# Order of the 15 coefficients c_k; "XY" means X on D1 and Y on D2.
PAULI_LABELS = ["XI", "YI", "ZI", "IX", "XX", "YX", "ZX", "IY", "XY", "YY", "ZY", "IZ", "XZ", "YZ", "ZZ"]
PAULI_BASIS = tf.constant(np.stack([np.kron(PAULI[a], PAULI[b]) for a, b in PAULI_LABELS]), tf.complex128)


def hamiltonian(coefficients):
    """H = sum_k c_k P_k as a 4x4 matrix."""
    c = tf.cast(tf.reshape(coefficients, [15]), tf.complex128)
    return tf.reduce_sum(c[:, None, None] * PAULI_BASIS, axis=0)


def projector(wire, outcome):
    """|outcome><outcome| on one wire, identity on the other three (16x16)."""
    single = np.diag([1, 0] if outcome == 0 else [0, 1]).astype(np.complex128)
    operator = np.array([[1]], dtype=np.complex128)
    for w in range(4):
        operator = np.kron(operator, single if w == wire else PAULI["I"])
    return tf.constant(operator, tf.complex128)


PROJECTORS = {wire: (projector(wire, 0), projector(wire, 1)) for wire in ANCILLAS}


# ---------------------------------------------------------------------------------------------------
# Quantum circuits (density-matrix simulation)
# ---------------------------------------------------------------------------------------------------
class DefaultMixedTensordot(qml.devices.DefaultMixed):
    """PennyLane's density-matrix simulator, applying noise channels by tensordot.

    This is a compatibility fix for PennyLane 0.38.1; it changes how a channel is computed, not which
    channel is applied.
    """

    def _apply_channel(self, kraus, wires):
        self._apply_channel_tensordot(kraus, wires)


p_rotation = tf.constant(P_ROTATION, tf.float64)
p_crx = tf.constant(P_CRX, tf.float64)


def set_noise_scale(scale):
    """Use noise scale s (one of NOISE_SCALES) for the circuits; call it before creating Training."""
    global NOISE_SCALE, P_ROTATION, P_CRX, p_rotation, p_crx
    if float(scale) not in NOISE_SCALES:
        raise ValueError(f"noise scale {scale} is not one of {NOISE_SCALES}")
    NOISE_SCALE = float(scale)
    P_ROTATION = 2.5e-4 * NOISE_SCALE
    P_CRX = 1.25e-3 * NOISE_SCALE
    p_rotation = tf.constant(P_ROTATION, tf.float64)
    p_crx = tf.constant(P_CRX, tf.float64)


def noisy_step_gates(theta):
    """One step of the circuit with its noise: each gate is followed by depolarizing channels (Eq. 14)."""
    index = 0
    for wire in range(4):
        qml.RX(theta[index], wires=wire)
        qml.DepolarizingChannel(p_rotation, wires=wire)
        index += 1
    for wire in range(4):
        qml.RY(theta[index], wires=wire)
        qml.DepolarizingChannel(p_rotation, wires=wire)
        index += 1
    for control, target in CRX_GATES:
        qml.CRX(theta[index], wires=[control, target])
        qml.DepolarizingChannel(p_crx, wires=control)
        qml.DepolarizingChannel(p_crx, wires=target)
        index += 1


@qml.qnode(DefaultMixedTensordot(wires=4), interface="tf")
def step_circuit(system_state, theta):
    """Steps 1-4: system state on D1, D2, ancillas start in |0>; returns the full 4-qubit state."""
    qml.QubitDensityMatrix(tf.reshape(system_state, [4, 4]), wires=[D1, D2])
    noisy_step_gates(theta)
    return qml.density_matrix([D1, D2, A1, A2])


@qml.qnode(DefaultMixedTensordot(wires=4), interface="tf")
def final_step_circuit(system_state, theta):
    """Step 5: same gates; returns the system state with both ancillas traced out."""
    qml.QubitDensityMatrix(tf.reshape(system_state, [4, 4]), wires=[D1, D2])
    noisy_step_gates(theta)
    return qml.density_matrix([D1, D2])


@qml.qnode(qml.device("default.qubit", wires=2), interface="tf")
def random_pure_state(params):
    """Fig. 1: RY(2 alpha) and CNOT set the Schmidt coefficients, then a local rotation on each qubit."""
    alpha, a, b, c, d, e, f = tf.unstack(params)
    qml.RY(2.0 * alpha, wires=0)
    qml.CNOT(wires=[0, 1])
    qml.RZ(a, wires=0)
    qml.RY(b, wires=0)
    qml.RZ(c, wires=0)
    qml.RZ(d, wires=1)
    qml.RY(e, wires=1)
    qml.RZ(f, wires=1)
    return qml.density_matrix([0, 1])


# ---------------------------------------------------------------------------------------------------
# Random training input (drawn fresh at every update) and ancilla measurement
# ---------------------------------------------------------------------------------------------------
def sample_training_input(rng, mixture_rng):
    """Random mixed initial state (Eq. 1) and random Hamiltonian coefficients.

    The draws come in a fixed order: first pure state and H from rng, the other four pure states and
    the mixture weights from mixture_rng.
    """
    first_params = rng.uniform([7], 0.0, 2.0 * np.pi, dtype=tf.float64)
    first_state = random_pure_state(first_params)
    coefficients = rng.uniform([1, 15], -1.0, 1.0, dtype=tf.float64)
    other_params = mixture_rng.uniform([MIXTURE_COMPONENTS - 1, 7], 0.0, 2.0 * np.pi, dtype=tf.float64)
    pure_states = [first_state] + [random_pure_state(other_params[k]) for k in range(MIXTURE_COMPONENTS - 1)]
    weights = mixture_rng.uniform([MIXTURE_COMPONENTS], 0.0, 1.0, dtype=tf.float64)
    weights = weights / tf.reduce_sum(weights)
    mixed_state = tf.reduce_sum(tf.cast(weights[:, None, None], tf.complex128)
                                * tf.cast(tf.stack(pure_states), tf.complex128), axis=0)
    return mixed_state, coefficients


def measure_and_trace_ancillas(state, measured_wires, rng):
    """Measure the chosen ancillas in Z one after another, then trace out all ancillas.

    Each outcome is sampled with its Born probability and the state collapses accordingly.
    Returns the 2-qubit system state and the outcomes (+1 for |0>, -1 for |1>) as a [1, n] row.
    """
    outcomes = []
    for wire in measured_wires:
        project_0, project_1 = PROJECTORS[wire]
        prob_0 = tf.maximum(tf.math.real(tf.linalg.trace(project_0 @ state)), 1.0e-15)
        prob_1 = tf.maximum(tf.math.real(tf.linalg.trace(project_1 @ state)), 1.0e-15)
        got_0 = rng.uniform([], dtype=tf.float64) < prob_0 / (prob_0 + prob_1)
        state_0 = (project_0 @ state @ project_0) / tf.cast(prob_0, tf.complex128)
        state_1 = (project_1 @ state @ project_1) / tf.cast(prob_1, tf.complex128)
        state = tf.cond(got_0, lambda: state_0, lambda: state_1)
        outcomes.append(tf.where(got_0, 1.0, -1.0))
    system_state = qml.math.partial_trace(state, indices=ANCILLAS)
    if outcomes:
        feedback = tf.cast(tf.reshape(tf.stack(outcomes), [1, len(measured_wires)]), tf.float64)
    else:
        feedback = tf.zeros([1, 0], dtype=tf.float64)
    return system_state, feedback


# ---------------------------------------------------------------------------------------------------
# The RNN: one LSTM cell per step, memory (h, c) handed from RNN_t to RNN_{t+1}
# ---------------------------------------------------------------------------------------------------
def build_lstms(n_measured):
    """RNN_1 reads the 15 coefficients; RNN_2..RNN_5 read the n_measured outcomes and the coefficients."""
    lstms = [tf.keras.layers.LSTM(N_ANGLES, return_state=True) for _ in range(TIME_STEPS)]
    # Create the weights now, in step order; for a given seed this fixes the random initialization.
    for t, lstm in enumerate(lstms):
        width = 15 if t == 0 else 15 + n_measured
        lstm(tf.zeros([1, 1, width], dtype=tf.float64))
    return lstms


def prepare_state(lstms, initial_state, coefficients, measured_wires, rng):
    """Run the 5-step quantum-classical recurrence (Fig. 3) and return the prepared system state."""
    state = tf.reshape(initial_state, [4, 4])
    coefficients = tf.reshape(coefficients, [1, 15])
    feedback = tf.zeros([1, len(measured_wires)], dtype=tf.float64)
    h = c = None
    for t, lstm in enumerate(lstms):
        rnn_input = coefficients if t == 0 else tf.concat([feedback, coefficients], axis=1)
        rnn_input = tf.reshape(rnn_input, [1, 1, -1])
        if t == 0:
            h, _, c = lstm(rnn_input, training=True)
        else:
            h, _, c = lstm(rnn_input, initial_state=[h, c], training=True)
        theta = tf.reshape(h, [N_ANGLES]) * ANGLE_SCALE
        if t < TIME_STEPS - 1:
            full_state = step_circuit(state, theta)
            state, feedback = measure_and_trace_ancillas(full_state, measured_wires, rng)
        else:
            state = final_step_circuit(state, theta)
    return state


def loss_and_fidelity(rho, coefficients):
    """Loss Tr(rho H) - E_0 and ground state fidelity <g|rho|g>, from exact diagonalization of H."""
    h_matrix = hamiltonian(coefficients)
    energy = tf.math.real(tf.linalg.trace(rho @ h_matrix))
    eigenvalues, eigenvectors = tf.linalg.eigh(tf.stop_gradient(h_matrix))
    ground_energy = tf.math.real(eigenvalues[0])
    ground = tf.reshape(eigenvectors[:, 0], [4, 1])
    fidelity = tf.math.real(tf.reshape(tf.linalg.adjoint(ground) @ rho @ ground, []))
    return energy - ground_energy, fidelity


# ---------------------------------------------------------------------------------------------------
# Training setup
# ---------------------------------------------------------------------------------------------------
class Training:
    """Everything one run needs: the 5 LSTMs, Adam, and the two random generators."""

    def __init__(self, ancillas, seed):
        self.measured_wires = MEASURED_ANCILLAS[ancillas]
        tf.keras.backend.clear_session()
        random.seed(seed)
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)            # seeds the LSTM weight initialization
        self.rng = tf.random.Generator.from_seed(seed)  # first pure state, H and measurement outcomes
        self.mixture_rng = tf.random.Generator.from_seed(seed + MIXTURE_SEED_OFFSET)
        self.optimizer = tf.keras.optimizers.Adam()     # default settings, learning rate 0.001
        self.lstms = build_lstms(len(self.measured_wires))
        self.variables = [v for lstm in self.lstms for v in lstm.trainable_variables]
        self.optimizer.build(self.variables)
        self.train_step = tf.function(self._train_step)

    def _train_step(self):
        """One update on one fresh random input (H and rho_0); returns its loss and fidelity.

        The gradient follows the sampled measurement outcomes; it omits the dependence of the outcome
        probabilities on the weights.
        """
        with tf.GradientTape() as tape:
            initial_state, coefficients = sample_training_input(self.rng, self.mixture_rng)
            rho = prepare_state(self.lstms, initial_state, coefficients, self.measured_wires, self.rng)
            loss, fidelity = loss_and_fidelity(rho, coefficients)
        gradients = tape.gradient(loss, self.variables)
        self.optimizer.apply_gradients(zip(gradients, self.variables))
        return loss, fidelity


# ---------------------------------------------------------------------------------------------------
# Main loop: train until the update or time limit, print progress, save checkpoints
# ---------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ancillas", choices=sorted(MEASURED_ANCILLAS), default="both_measured")
    parser.add_argument("--noise-scale", type=float, choices=NOISE_SCALES, default=1.0)
    parser.add_argument("--worker", type=int, default=0, help="RNN index 0-31 (sets the seed used for the paper)")
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=48.0, help="cumulative training time limit")
    parser.add_argument("--print-every", type=int, default=1000)
    parser.add_argument("--checkpoint-minutes", type=float, default=5.0)
    parser.add_argument("--output-dir", default=None, help="default: output_<ancillas>_s<noise scale>_seed<seed>")
    args = parser.parse_args()

    set_noise_scale(args.noise_scale)
    seed = paper_seed(args.ancillas, args.worker, NOISE_SCALE)
    output = Path(args.output_dir or f"output_{args.ancillas}_s{NOISE_SCALE:g}_seed{seed}")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists():               # resuming: must be the same run
        previous = json.loads((output / "config.json").read_text())
        if (previous["ancillas"], previous["seed"], previous["noise_scale"]) != (args.ancillas, seed, NOISE_SCALE):
            raise SystemExit(f"{output} holds the run {previous['ancillas']}, noise scale {previous['noise_scale']}, "
                             f"seed {previous['seed']}; use another --output-dir for {args.ancillas}, noise scale "
                             f"{NOISE_SCALE}, seed {seed}")
    (output / "config.json").write_text(json.dumps({
        "ancillas": args.ancillas, "measured_wires": MEASURED_ANCILLAS[args.ancillas], "seed": seed,
        "worker": args.worker, "noise_scale": NOISE_SCALE, "p_rotation": P_ROTATION, "p_crx": P_CRX,
        "time_steps": TIME_STEPS, "angle_scale": ANGLE_SCALE, "crx_gates": CRX_GATES,
        "max_updates": args.max_updates, "max_hours": args.max_hours}, indent=2))

    run = Training(args.ancillas, seed)
    update = tf.Variable(0, dtype=tf.int64)              # updates done so far
    elapsed = tf.Variable(0.0, dtype=tf.float64)         # cumulative training seconds
    checkpoint = tf.train.Checkpoint(lstms=run.lstms, optimizer=run.optimizer, rng=run.rng,
                                     mixture_rng=run.mixture_rng, update=update, elapsed=elapsed)
    manager = tf.train.CheckpointManager(checkpoint, str(output / "checkpoints"), max_to_keep=2)
    losses, fidelities = [], []
    if manager.latest_checkpoint:                        # resume where the last run stopped
        checkpoint.restore(manager.latest_checkpoint)
        saved = np.load(output / "history.npz")
        losses = list(saved["loss"][:int(update.numpy())])
        fidelities = list(saved["fidelity"][:int(update.numpy())])
        print(f"resumed at update {int(update.numpy())}, {elapsed.numpy() / 3600:.2f} h trained", flush=True)

    def save():
        np.savez(output / "history.npz", loss=np.array(losses), fidelity=np.array(fidelities))
        manager.save()

    print(f"{args.ancillas}, seed {seed}, noise scale {NOISE_SCALE}", flush=True)
    last_save = time.monotonic()
    # Training starts here: each pass is one update on one fresh random sample.
    while True:
        if args.max_updates is not None and int(update.numpy()) >= args.max_updates:
            break
        if elapsed.numpy() >= args.max_hours * 3600:
            break
        start = time.monotonic()
        loss, fidelity = run.train_step()
        elapsed.assign_add(time.monotonic() - start)
        update.assign_add(1)
        losses.append(float(loss))
        fidelities.append(float(fidelity))
        n = int(update.numpy())
        if n % args.print_every == 0:
            recent = slice(-args.print_every, None)
            print(f"update {n}: loss {losses[-1]:.6f}, fidelity {fidelities[-1]:.6f}; "
                  f"mean of last {args.print_every}: loss {np.mean(losses[recent]):.6f}, "
                  f"fidelity {np.mean(fidelities[recent]):.6f}; {elapsed.numpy() / 3600:.2f} h", flush=True)
        if time.monotonic() - last_save >= args.checkpoint_minutes * 60:
            save()
            last_save = time.monotonic()
    save()
    print(f"stopped after {int(update.numpy())} updates, {elapsed.numpy() / 3600:.2f} h; "
          f"last training loss {losses[-1] if losses else float('nan'):.6f} (one sample, before its update)",
          flush=True)


if __name__ == "__main__":
    main()
