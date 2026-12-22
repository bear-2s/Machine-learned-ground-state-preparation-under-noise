"""Train one RNN to prepare four-qubit cluster-Ising ground states (paper Sec. III.C, Fig. 7).

What one training update does (paper Secs. II and III.C):
  1. Draw lambda uniform in [0, 1) for the cluster-Ising Hamiltonian
     H(lambda) = -sum_i Z_{i-1} X_i Z_{i+1} + lambda sum_i Y_i Y_{i+1} (4 sites, periodic, Eq. 13)
     and a random mixed four-qubit initial state rho_0 (a random mixture of K random pure states, K uniform
     in 1..16, Eq. 1). Each pure state comes from a circuit that can reach every four-qubit pure state.
  2. Run t_max = 5 recurrent steps (Fig. 3). At step t, RNN_t (one LSTM cell) reads lambda and the ancilla
     outcomes of step t-1 and outputs the 38 gate angles of the step circuit (Eq. 8).
     The circuit acts on D1-D4 (system) and fresh |0> ancillas A1, A2: RX and RY on every qubit, 14 CRX
     gates (D1, D2 control A1; D3, D4 control A2; a ring D1-D2-D3-D4 in both directions; A1 controls D1,
     A2 controls D3), then a final RX and RY on every qubit. At steps 1-4 both ancillas are measured in Z
     and the outcomes (+1 or -1) go to the next RNN; then both are traced out. At step 5 they are traced
     out unread.
  3. Loss = Tr(rho_5 H) - E_0, the energy of the prepared state (Eq. 9) shifted by the exact ground
     energy E_0 so that its minimum is 0 (the shift does not change the gradient). One Adam update.

With --worker K it uses the seed of RNN K among the 10 RNNs trained for the paper; a given seed always
gives the same random draws in the same order.

Usage (one RNN per run; the 10 RNNs of Fig. 7 are workers 1-10):
  python cluster_ising_training.py --worker 1

Options:
  --worker K               seed of RNN K (1-10, default 1) of the 10 trained for the paper
  --max-hours H            stop after H hours of cumulative training (default 4, as in the paper)
  --max-updates N          stop after N updates (for a short test, e.g. --max-updates 100)
  --print-every N          print loss and fidelity every N updates (default 1000)
  --checkpoint-minutes M   save a checkpoint every M minutes (default 5)
  --output-dir DIR         where config.json, history.npz and checkpoints go (default output_seed<seed>);
                           rerunning the same run resumes from the last checkpoint, and a different run
                           in the same DIR is refused
"""
import os

# One CPU thread per run, no GPU (the paper's runs trained each RNN on its own core).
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
TIME_STEPS = 5                       # t_max
ANGLE_SCALE = 4.5                    # gate angle = LSTM output (in [-1, 1]) * 4.5
LAMBDA_RANGE = (0.0, 1.0)            # lambda uniform in [0, 1)
MAX_COMPONENTS = 16                  # up to 16 pure states in each mixed initial state
STATE_ANGLES = 33                    # angles of the pure-state circuit

D1, D2, D3, D4, A1, A2 = 0, 1, 2, 3, 4, 5   # wires: system qubits D1-D4; ancillas A1, A2
SYSTEM = [D1, D2, D3, D4]
ANCILLAS = [A1, A2]                  # both measured and fed back at steps 1-4
N_WIRES = 6
# Step circuit: RX on every wire, RY on every wire, then these CRX gates, as (control, target), then a
# final RX on every wire and RY on every wire.
CRX_GATES = [(D1, A1), (D2, A1), (D3, A2), (D4, A2),      # the system qubits control the ancillas
             (D1, D2), (D2, D3), (D3, D4), (D4, D1),      # ring, one direction
             (D2, D1), (D3, D2), (D4, D3), (D1, D4),      # ring, other direction
             (A1, D1), (A2, D3)]                          # the ancillas control D1 and D3
N_ANGLES = 2 * N_WIRES + len(CRX_GATES) + 2 * N_WIRES     # 38 angles per step

# Seeds used for the paper's runs: seed = base + 1009 * index + 17; workers 1-5 use the first base with
# index 1-5, workers 6-10 the second base with index 1-5.
SEED_BASES = (2_026_121_870, 2_026_122_046)
MIXTURE_SEED_OFFSET = 7_001_005      # K, the other pure states and the mixture weights use a second generator


def paper_seed(worker):
    if worker not in range(1, 11):
        raise ValueError(f"worker must be 1-10, not {worker}")
    base, index = (SEED_BASES[0], worker) if worker <= 5 else (SEED_BASES[1], worker - 5)
    return base + 1009 * index + 17


# ---------------------------------------------------------------------------------------------------
# Hamiltonian and measurement operators
# ---------------------------------------------------------------------------------------------------
PAULI = {"I": np.eye(2, dtype=np.complex128),
         "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
         "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
         "Z": np.diag([1.0, -1.0]).astype(np.complex128)}


def pauli_string(ops):
    """Product of single-site Paulis on the 4 system qubits, e.g. {0: Z, 1: X, 2: Z} (16x16)."""
    operator = np.eye(1, dtype=np.complex128)
    for site in range(4):
        operator = np.kron(operator, ops.get(site, PAULI["I"]))
    return operator


# Sites are periodic: site -1 is D4 and site 4 is D1.
CLUSTER_TERM = -sum(pauli_string({(i - 1) % 4: PAULI["Z"], i: PAULI["X"], (i + 1) % 4: PAULI["Z"]})
                    for i in range(4))
YY_TERM = sum(pauli_string({i: PAULI["Y"], (i + 1) % 4: PAULI["Y"]}) for i in range(4))
CLUSTER_TF = tf.constant(CLUSTER_TERM, tf.complex128)
YY_TF = tf.constant(YY_TERM, tf.complex128)


def hamiltonian(lam):
    """H(lambda) as a 16x16 matrix."""
    return CLUSTER_TF + tf.cast(tf.reshape(lam, []), tf.complex128) * YY_TF


def projector(wire, outcome):
    """|outcome><outcome| on one wire, identity on the other five (64x64)."""
    single = np.diag([1, 0] if outcome == 0 else [0, 1]).astype(np.complex128)
    operator = np.array([[1]], dtype=np.complex128)
    for w in range(N_WIRES):
        operator = np.kron(operator, single if w == wire else PAULI["I"])
    return tf.constant(operator, tf.complex128)


PROJECTORS = {wire: (projector(wire, 0), projector(wire, 1)) for wire in ANCILLAS}


# ---------------------------------------------------------------------------------------------------
# Quantum circuits (density-matrix simulation)
# ---------------------------------------------------------------------------------------------------
class DefaultMixedTensordot(qml.devices.DefaultMixed):
    """PennyLane's density-matrix simulator, applying channels by tensordot.

    This is a compatibility fix for PennyLane 0.38.1; it changes how a channel is computed, not which
    channel is applied (the circuit here has no noise channels).
    """

    def _apply_channel(self, kraus, wires):
        self._apply_channel_tensordot(kraus, wires)


def step_gates(theta):
    """One step of the circuit: RX, RY on every wire, the CRX gates, then RX, RY on every wire again."""
    index = 0
    for gate in (qml.RX, qml.RY):
        for wire in range(N_WIRES):
            gate(theta[index], wires=wire)
            index += 1
    for control, target in CRX_GATES:
        qml.CRX(theta[index], wires=[control, target])
        index += 1
    for gate in (qml.RX, qml.RY):
        for wire in range(N_WIRES):
            gate(theta[index], wires=wire)
            index += 1


@qml.qnode(DefaultMixedTensordot(wires=N_WIRES), interface="tf")
def step_circuit(system_state, theta):
    """Steps 1-4: system state on D1-D4, ancillas start in |0>; returns the full 6-qubit state."""
    qml.QubitDensityMatrix(tf.reshape(system_state, [16, 16]), wires=SYSTEM)
    step_gates(theta)
    return qml.density_matrix(list(range(N_WIRES)))


@qml.qnode(DefaultMixedTensordot(wires=N_WIRES), interface="tf")
def final_step_circuit(system_state, theta):
    """Step 5: same gates; returns the system state with both ancillas traced out."""
    qml.QubitDensityMatrix(tf.reshape(system_state, [16, 16]), wires=SYSTEM)
    step_gates(theta)
    return qml.density_matrix(SYSTEM)


# Random pure states, simulated directly as state vectors (wire 0 = D1 is the most significant bit).
# einsum strings that apply a 2x2 gate (one per state, [C, 2, 2]) to qubit q of C state vectors [C, 2, 2, 2, 2].
ONE_QUBIT_EINSUM = ["cab,cbjkl->cajkl", "cab,cibkl->ciakl", "cab,cijbl->cijal", "cab,cijkb->cijka"]


def cnot_permutation(control, target):
    """CNOT on 4 qubits as a reordering of the 16 amplitudes: new[i] = old[perm[i]]."""
    perm = np.arange(16)
    for index in range(16):
        if (index >> (3 - control)) & 1:
            perm[index] = index ^ (1 << (3 - target))
    return tf.constant(perm, dtype=tf.int32)


CNOT = {pair: cnot_permutation(*pair) for pair in [(0, 1), (1, 0), (0, 2), (1, 3), (2, 3), (3, 2)]}


def rz(t):
    phase = tf.complex(tf.zeros_like(t), 0.5 * t)
    zero = tf.zeros_like(phase)
    return tf.stack([tf.stack([tf.exp(-phase), zero], -1), tf.stack([zero, tf.exp(phase)], -1)], -2)


def ry(t):
    c, s = tf.cast(tf.cos(t / 2), tf.complex128), tf.cast(tf.sin(t / 2), tf.complex128)
    return tf.stack([tf.stack([c, -s], -1), tf.stack([s, c], -1)], -2)


def u3(a, b, c):
    """General single-qubit rotation RZ(a) RY(b) RZ(c)."""
    return rz(a) @ ry(b) @ rz(c)


def random_pure_states(angles):
    """C angle sets [C, 33] -> C four-qubit state vectors [C, 16].

    The circuit reaches every four-qubit pure state: RY, CNOT, RY, CNOT on (D1, D2) set the four Schmidt
    coefficients across (D1 D2 | D3 D4); CNOTs D1->D3 and D2->D4 copy them to the other pair; then a
    general two-qubit unitary (3-CNOT form, 15 angles) acts on (D1, D2) and another on (D3, D4).
    """
    count = tf.shape(angles)[0]
    v = tf.tile(tf.one_hot([0], 16, dtype=tf.complex128), [count, 1])

    def one(vector, gate, wire):
        shaped = tf.reshape(vector, [count, 2, 2, 2, 2])
        return tf.reshape(tf.einsum(ONE_QUBIT_EINSUM[wire], gate, shaped), [count, 16])

    def cnot(vector, control, target):
        return tf.gather(vector, CNOT[(control, target)], axis=1)

    def two_qubit(vector, p, upper, lower):
        vector = one(vector, u3(p[:, 0], p[:, 1], p[:, 2]), upper)
        vector = one(vector, u3(p[:, 3], p[:, 4], p[:, 5]), lower)
        vector = cnot(vector, lower, upper)
        vector = one(vector, rz(p[:, 6]), upper)
        vector = one(vector, ry(p[:, 7]), lower)
        vector = cnot(vector, upper, lower)
        vector = one(vector, ry(p[:, 8]), lower)
        vector = cnot(vector, lower, upper)
        vector = one(vector, u3(p[:, 9], p[:, 10], p[:, 11]), upper)
        return one(vector, u3(p[:, 12], p[:, 13], p[:, 14]), lower)

    v = one(v, ry(angles[:, 0]), 0)
    v = one(v, ry(angles[:, 1]), 1)
    v = cnot(v, 0, 1)
    v = one(v, ry(angles[:, 2]), 1)
    v = cnot(v, 0, 1)
    v = cnot(v, 0, 2)
    v = cnot(v, 1, 3)
    v = two_qubit(v, angles[:, 3:18], 0, 1)
    return two_qubit(v, angles[:, 18:33], 2, 3)


# ---------------------------------------------------------------------------------------------------
# Random training input (drawn fresh at every update) and ancilla measurement
# ---------------------------------------------------------------------------------------------------
def sample_training_input(rng, mixture_rng):
    """Random mixed initial state (Eq. 1) and random lambda.

    The draws come in a fixed order: lambda and the first pure state from rng; then K, the other 15 pure
    states and 16 weights from mixture_rng. All 16 are always drawn and the weights beyond K are set to 0,
    so the number of draws does not depend on K.
    """
    lam = rng.uniform([1, 1], LAMBDA_RANGE[0], LAMBDA_RANGE[1], dtype=tf.float64)
    first_angles = rng.uniform([1, STATE_ANGLES], 0.0, 2.0 * np.pi, dtype=tf.float64)
    n_components = mixture_rng.uniform([], 1, MAX_COMPONENTS + 1, dtype=tf.int64)
    other_angles = mixture_rng.uniform([MAX_COMPONENTS - 1, STATE_ANGLES], 0.0, 2.0 * np.pi, dtype=tf.float64)
    raw = mixture_rng.uniform([MAX_COMPONENTS], 0.0, 1.0, dtype=tf.float64)
    used = tf.cast(tf.range(MAX_COMPONENTS, dtype=tf.int64) < n_components, tf.float64)
    weights = raw * used / tf.reduce_sum(raw * used)
    vectors = random_pure_states(tf.concat([first_angles, other_angles], axis=0))
    mixed_state = tf.einsum("k,ki,kj->ij", tf.cast(weights, tf.complex128), vectors, tf.math.conj(vectors))
    return mixed_state, lam


def measure_and_trace_ancillas(state, rng):
    """Measure A1 then A2 in Z, then trace out both ancillas.

    Each outcome is sampled with its Born probability and the state collapses accordingly.
    Returns the 4-qubit system state and the outcomes (+1 for |0>, -1 for |1>) as a [1, 2] row.
    """
    outcomes = []
    for wire in ANCILLAS:
        project_0, project_1 = PROJECTORS[wire]
        prob_0 = tf.maximum(tf.math.real(tf.linalg.trace(project_0 @ state)), 1.0e-15)
        prob_1 = tf.maximum(tf.math.real(tf.linalg.trace(project_1 @ state)), 1.0e-15)
        got_0 = rng.uniform([], dtype=tf.float64) < prob_0 / (prob_0 + prob_1)
        state_0 = (project_0 @ state @ project_0) / tf.cast(prob_0, tf.complex128)
        state_1 = (project_1 @ state @ project_1) / tf.cast(prob_1, tf.complex128)
        state = tf.cond(got_0, lambda: state_0, lambda: state_1)
        outcomes.append(tf.where(got_0, 1.0, -1.0))
    system_state = qml.math.partial_trace(state, indices=ANCILLAS)
    feedback = tf.cast(tf.reshape(tf.stack(outcomes), [1, len(ANCILLAS)]), tf.float64)
    return system_state, feedback


# ---------------------------------------------------------------------------------------------------
# The RNN: one LSTM cell per step, memory (h, c) handed from RNN_t to RNN_{t+1}
# ---------------------------------------------------------------------------------------------------
def build_lstms():
    """RNN_1 reads lambda; RNN_2..RNN_5 read the 2 outcomes and lambda."""
    lstms = [tf.keras.layers.LSTM(N_ANGLES, return_state=True) for _ in range(TIME_STEPS)]
    # Create the weights now, in step order; for a given seed this fixes the random initialization.
    for t, lstm in enumerate(lstms):
        width = 1 if t == 0 else 1 + len(ANCILLAS)
        lstm(tf.zeros([1, 1, width], dtype=tf.float64))
    return lstms


def prepare_state(lstms, initial_state, lam, rng):
    """Run the 5-step quantum-classical recurrence (Fig. 3) and return the prepared system state."""
    state = tf.reshape(initial_state, [16, 16])
    lam = tf.reshape(lam, [1, 1])
    feedback = tf.zeros([1, len(ANCILLAS)], dtype=tf.float64)
    h = c = None
    for t, lstm in enumerate(lstms):
        rnn_input = lam if t == 0 else tf.concat([feedback, lam], axis=1)
        rnn_input = tf.reshape(rnn_input, [1, 1, -1])
        if t == 0:
            h, _, c = lstm(rnn_input, training=True)
        else:
            h, _, c = lstm(rnn_input, initial_state=[h, c], training=True)
        theta = tf.reshape(h, [N_ANGLES]) * ANGLE_SCALE
        if t < TIME_STEPS - 1:
            full_state = step_circuit(state, theta)
            state, feedback = measure_and_trace_ancillas(full_state, rng)
        else:
            state = final_step_circuit(state, theta)
    return state


def loss_and_fidelity(rho, lam):
    """Loss Tr(rho H) - E_0 and ground state fidelity <g|rho|g>, from exact diagonalization of H."""
    h_matrix = hamiltonian(lam)
    energy = tf.math.real(tf.linalg.trace(rho @ h_matrix))
    ground_energy = tf.stop_gradient(tf.math.real(tf.linalg.eigvalsh(h_matrix)[0]))
    _, eigenvectors = tf.linalg.eigh(tf.stop_gradient(h_matrix))
    ground = tf.reshape(eigenvectors[:, 0], [16, 1])
    fidelity = tf.math.real(tf.reshape(tf.linalg.adjoint(ground) @ rho @ ground, []))
    return energy - ground_energy, fidelity


# ---------------------------------------------------------------------------------------------------
# Training setup
# ---------------------------------------------------------------------------------------------------
class Training:
    """Everything one run needs: the 5 LSTMs, Adam, and the two random generators."""

    def __init__(self, seed):
        tf.keras.backend.clear_session()
        random.seed(seed)
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)            # seeds the LSTM weight initialization
        self.rng = tf.random.Generator.from_seed(seed)  # lambda, first pure state and measurement outcomes
        self.mixture_rng = tf.random.Generator.from_seed(seed + MIXTURE_SEED_OFFSET)
        self.optimizer = tf.keras.optimizers.Adam()     # default settings, learning rate 0.001
        self.lstms = build_lstms()
        self.variables = [v for lstm in self.lstms for v in lstm.trainable_variables]
        self.optimizer.build(self.variables)
        self.train_step = tf.function(self._train_step)

    def _train_step(self):
        """One update on one fresh random input (lambda and rho_0); returns its loss and fidelity.

        The gradient follows the sampled measurement outcomes; it omits the dependence of the outcome
        probabilities on the weights.
        """
        with tf.GradientTape() as tape:
            initial_state, lam = sample_training_input(self.rng, self.mixture_rng)
            rho = prepare_state(self.lstms, initial_state, lam, self.rng)
            loss, fidelity = loss_and_fidelity(rho, lam)
        gradients = tape.gradient(loss, self.variables)
        self.optimizer.apply_gradients(zip(gradients, self.variables))
        return loss, fidelity


# ---------------------------------------------------------------------------------------------------
# Main loop: train until the update or time limit, print progress, save checkpoints
# ---------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", type=int, default=1, choices=range(1, 11),
                        help="RNN index 1-10 (sets the seed used for the paper)")
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=4.0, help="cumulative training time limit")
    parser.add_argument("--print-every", type=int, default=1000)
    parser.add_argument("--checkpoint-minutes", type=float, default=5.0)
    parser.add_argument("--output-dir", default=None, help="default: output_seed<seed>")
    args = parser.parse_args()

    seed = paper_seed(args.worker)
    output = Path(args.output_dir or f"output_seed{seed}")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists():               # resuming: must be the same run
        previous = json.loads((output / "config.json").read_text())
        if previous["seed"] != seed:
            raise SystemExit(f"{output} holds the run with seed {previous['seed']}; "
                             f"use another --output-dir for seed {seed}")
    (output / "config.json").write_text(json.dumps({
        "seed": seed, "worker": args.worker, "measured_wires": ANCILLAS, "time_steps": TIME_STEPS,
        "angle_scale": ANGLE_SCALE, "lambda_range": LAMBDA_RANGE, "crx_gates": CRX_GATES,
        "max_updates": args.max_updates, "max_hours": args.max_hours}, indent=2))

    run = Training(seed)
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

    print(f"cluster-Ising, seed {seed}", flush=True)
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
