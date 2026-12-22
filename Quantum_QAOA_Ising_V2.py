# Quantum_QAOA_Ising V2 



# =====================================================================
# Quantum_QAOA_Ising_V2.py
# =====================================================================
#
# QUANTUM PREDICTIVE CORE
#
# Unitary Historical Quantum Memory
# Quantum Expectation Values
# Ising Hamiltonian
# Quantum Approximate Optimization Algorithm
# Number Preserving XY Mixer
# Exact Resource Allocation
# Exact Global MAP
#
# NO CLASSICAL ML
# NO CLASSICAL REGRESSION
# NO EM
# NO ADAM
# NO RIDGE
# NO L-BFGS-B
# NO RANDOM SAMPLING
#
# LOTO 7/39
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro 16 GB RAM
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random
import math
import re
import itertools
import hashlib

from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator


random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N = 39
K = 7
B = 13
D = 1 << B

MAX_RUN = 4

DETAILS = False
RUN_INTERNAL_CHECKS = True

LINE = "=" * 66

P0 = K / N
P2 = K * (K - 1) / (N * (N - 1))

THETA0 = 2.0 * math.asin(math.sqrt(P0))

I, J = np.triu_indices(B, 1)

N_FEATURES = B + len(I)

MASKS = np.arange(D, dtype=np.int64)

BITS = (
    (MASKS[:, None] >> np.arange(B)) & 1
).astype(np.int8)

COUNTS = BITS.sum(axis=1)

WEIGHTS = 1 << np.arange(B, dtype=np.int64)

ALLOCATIONS = tuple(
    (a, b, K - a - b)
    for a in range(K + 1)
    for b in range(K - a + 1)
)

# Fiksni raspored QAOA uglova.

GAMMA = (0.30, 0.60, 0.90)

BETA = (-0.24, -0.17, -0.09)

# Validacija bira intenzitet kvantne memorije.

MEMORY_CONFIGURATIONS = (
    (0.002, 0.009),
    (0.004, 0.014),
    (0.007, 0.021),
    (0.011, 0.033),
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def resolve_files():

    if all(p.is_file() for p in FILES):
        return FILES

    if all(p.is_file() for p in ALTERNATIVE_FILES):
        return ALTERNATIVE_FILES

    raise FileNotFoundError(
        "Nije pronadjena kompletna grupa CSV fajlova."
    )


# =====================================================================
# UCITAVANJE PODATAKA
# =====================================================================

def load_csv(path):

    rows = []

    with path.open("r", encoding="utf-8-sig") as f:

        for line_number, line in enumerate(f, 1):

            line = line.strip().replace('"', "")

            if not line:
                continue

            parts = [
                item for item in re.split(r"[,;\s|]+", line)
                if item
            ]

            if len(parts) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: ocekujem 7 brojeva."
                )

            row = tuple(sorted(map(int, parts)))

            if len(set(row)) != K or min(row) < 1 or max(row) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: neispravna kombinacija."
                )

            rows.append(row)

    require(len(rows) >= 150, "Nedovoljno istorijskih kola.")

    draws = np.asarray(rows, dtype=np.int64)

    encoded = np.zeros((len(draws), N), dtype=np.uint8)

    encoded[np.arange(len(draws))[:, None], draws - 1] = 1

    return encoded


def prepare_data(encoded):

    grouped = encoded.reshape(-1, 3, B)

    contexts = grouped.sum(axis=2, dtype=np.int64)

    codes = np.sum(
        grouped.astype(np.int64) * WEIGHTS,
        axis=2
    )

    pairs = grouped[:, :, I] * grouped[:, :, J]

    features = np.concatenate(
        (grouped, pairs),
        axis=2
    ).astype(np.uint8)

    require(
        np.array_equal(BITS[codes], grouped),
        "Pogresno kodiranje registara."
    )

    require(
        np.all(contexts.sum(axis=1) == K),
        "Neispravan broj aktivnih kubita."
    )

    return contexts, codes, features


# =====================================================================
# KVANTNA ISTORIJSKA MEMORIJA
# =====================================================================
#
# 3 registra
# 8 konteksta
# 13 memorija lokalnih polja po registru
# 78 memorija parova po registru
#
# Ukupno:
#
#     3 * 8 * 91 = 2184 dvokubitne memorije.
#
# Svaka memorija sadrzi cetiri kompleksne amplitude.
#
# Istorijski prelazi neposredno menjaju kvantno stanje.
#
# =====================================================================

class QuantumMemory:

    def __init__(self, config):

        self.strength, self.phase = config

        self.operators = self.build_operators()

        circuit = QuantumCircuit(2)

        circuit.h(0)

        circuit.ry(
            math.pi / 3.0,
            1
        )

        circuit.cz(0, 1)

        self.initial = np.asarray(
            Statevector.from_instruction(circuit).data,
            dtype=np.complex128
        )

        self.memory = np.broadcast_to(
            self.initial,
            (3, 8, N_FEATURES, 4)
        ).copy()

        self.types = np.zeros(
            N_FEATURES,
            dtype=np.int64
        )

        self.types[B:] = 1

        self.blocks = np.arange(3, dtype=np.int64)

        self.z = np.diag(
            [1.0, -1.0, 1.0, -1.0]
        ).astype(np.complex128)

        self.transitions = 0

    def transition_circuit(self, feature_type, previous, observed):

        structural = P0 if feature_type == 0 else P2

        signal = float(observed) - structural

        previous_signal = float(previous) - structural

        delta = float(observed) - float(previous)

        g = self.strength

        phase = self.phase

        circuit = QuantumCircuit(2)

        circuit.rz(
            phase * previous_signal,
            0
        )

        circuit.ry(
            -2.0 * g * signal,
            0
        )

        circuit.rx(
            0.73 * g * signal,
            1
        )

        circuit.rxx(
            0.61 * g * signal * previous_signal,
            0,
            1
        )

        circuit.rzz(
            0.47 * phase * delta,
            0,
            1
        )

        circuit.rz(
            -0.39 * phase * signal,
            1
        )

        return circuit

    def build_operators(self):

        operators = np.empty(
            (2, 2, 2, 4, 4),
            dtype=np.complex128
        )

        for feature_type in range(2):

            for previous in range(2):

                for observed in range(2):

                    circuit = self.transition_circuit(
                        feature_type,
                        previous,
                        observed
                    )

                    operators[
                        feature_type,
                        previous,
                        observed
                    ] = Operator(circuit).data

        identity = (
            operators.conj().swapaxes(-1, -2)
            @ operators
        )

        require(
            np.allclose(
                identity,
                np.eye(4),
                atol=1.0e-10,
                rtol=0.0
            ),
            "Operator kvantne memorije nije unitaran."
        )

        return operators

    def normalize(self):

        norms = np.sum(
            np.abs(self.memory) ** 2,
            axis=-1
        )

        require(
            np.all(np.isfinite(norms)),
            "Nekonacne amplitude memorije."
        )

        require(
            np.max(np.abs(norms - 1.0)) < 1.0e-8,
            "Kvantna memorija ne cuva normu."
        )

        self.memory /= np.sqrt(norms)[..., None]

    def update(self, contexts, previous, observed):

        current = self.memory[
            self.blocks,
            contexts
        ]

        operators = self.operators[
            self.types[None, :],
            previous,
            observed
        ]

        updated = np.einsum(
            "bfij,bfj->bfi",
            operators,
            current
        )

        self.memory[
            self.blocks,
            contexts
        ] = updated

        self.transitions += 1

        if self.transitions % 256 == 0:

            self.normalize()

    def fit(self, contexts, features, stop):

        for position in range(stop):

            self.update(
                contexts[position],
                features[position],
                features[position + 1]
            )

        self.normalize()

        require(
            self.transitions == stop,
            "Kvantna memorija nije obradila sve prelaze."
        )

        return self

    def coefficients(self, block, context):

        states = self.memory[
            block,
            context
        ]

        expectation = np.einsum(
            "bi,ij,bj->b",
            states.conj(),
            self.z,
            states
        )

        require(
            np.max(np.abs(expectation.imag)) < 1.0e-9,
            "Kvantno ocekivanje nije realno."
        )

        expectation = expectation.real

        require(
            np.max(np.abs(expectation)) <= 1.0 + 1.0e-9,
            "Neispravno kvantno ocekivanje."
        )

        fields = 0.80 * expectation[:B]

        interactions = 0.32 * expectation[B:]

        return fields, interactions


# =====================================================================
# KVANTNI ISING HAMILTONIJAN
# =====================================================================

def binary_to_ising(fields, interactions):

    z = 0.5 * fields.copy()

    np.add.at(z, I, 0.25 * interactions)

    np.add.at(z, J, 0.25 * interactions)

    zz = -0.25 * interactions

    constant = (
        -0.5 * fields.sum()
        -0.25 * interactions.sum()
    )

    return z, zz, constant


# =====================================================================
# QISKIT QAOA
# =====================================================================

def apply_xy_mixer(circuit, beta):

    for start in (0, 1):

        for q in range(start, B - 1, 2):

            circuit.rxx(
                float(beta),
                q,
                q + 1
            )

            circuit.ryy(
                float(beta),
                q,
                q + 1
            )

    circuit.rxx(
        float(beta),
        B - 1,
        0
    )

    circuit.ryy(
        float(beta),
        B - 1,
        0
    )


def quantum_qaoa(fields, interactions):

    z, zz, _ = binary_to_ising(
        fields,
        interactions
    )

    circuit = QuantumCircuit(B)

    # Pocetna stanja odredjuju kvantne
    # ocekivane vrednosti memorijskih kubita.

    for q in range(B):

        circuit.ry(
            float(THETA0 + 0.26 * fields[q]),
            q
        )

    # Fiksna trostepena QAOA evolucija.

    for gamma, beta in zip(GAMMA, BETA):

        for q in range(B):

            circuit.rz(
                float(2.0 * gamma * z[q]),
                q
            )

        for first, second, coefficient in zip(I, J, zz):

            angle = float(
                2.0 * gamma * coefficient
            )

            if abs(angle) > 1.0e-15:

                circuit.rzz(
                    angle,
                    int(first),
                    int(second)
                )

        apply_xy_mixer(
            circuit,
            beta
        )

    state = Statevector.from_instruction(
        circuit
    )

    amplitudes = np.asarray(
        state.data,
        dtype=np.complex128
    )

    probabilities = np.abs(
        amplitudes
    ) ** 2

    require(
        abs(probabilities.sum() - 1.0) < 1.0e-8,
        "QAOA stanje nije normalizovano."
    )

    return probabilities / probabilities.sum()


# =====================================================================
# FORMIRANJE KVANTNOG MODELA
# =====================================================================

def fit_model(contexts, features, stop, config):

    memory = QuantumMemory(config)

    memory.fit(
        contexts,
        features,
        stop
    )

    table = np.empty(
        (3, 8, D),
        dtype=np.float64
    )

    sectors = np.empty(
        (3, 8, 8),
        dtype=np.float64
    )

    for block in range(3):

        for context in range(8):

            fields, interactions = memory.coefficients(
                block,
                context
            )

            probabilities = quantum_qaoa(
                fields,
                interactions
            )

            table[block, context] = probabilities

            sectors[block, context] = np.bincount(
                COUNTS,
                weights=probabilities,
                minlength=B + 1
            )[:8]

    require(
        np.allclose(
            table.sum(axis=2),
            1.0,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Kvantne raspodele nisu normalizovane."
    )

    return table, sectors, memory


# =====================================================================
# EGZAKTNA NORMALIZACIJA
# =====================================================================

def partition(sectors):

    if sectors.ndim == 2:

        sectors = sectors[None, :, :]

    result = np.zeros(len(sectors))

    for a, b, c in ALLOCATIONS:

        result += (
            sectors[:, 0, a]
            * sectors[:, 1, b]
            * sectors[:, 2, c]
        )

    require(
        np.all(np.isfinite(result))
        and np.all(result > 0.0)
        and np.all(result <= 1.0 + 1.0e-9),
        "Neispravna globalna normalizacija."
    )

    return result


def score_model(model, contexts, codes, start, stop):

    table, sectors, _ = model

    previous = contexts[start:stop]

    targets = codes[start + 1:stop + 1]

    selected = table[
        np.arange(3)[None, :],
        previous,
        targets
    ]

    require(
        np.all(selected > 0.0),
        "Nulta masa istorijskog rezultata."
    )

    selected_sectors = sectors[
        np.arange(3)[None, :],
        previous
    ]

    normalizer = partition(
        selected_sectors
    )

    log_probability = (
        np.log(selected).sum(axis=1)
        - np.log(normalizer)
    )

    require(
        np.all(log_probability <= 1.0e-8),
        "Neispravna uslovna verovatnoca."
    )

    return -float(log_probability.mean())


# =====================================================================
# GRANICE REGISTARA
# =====================================================================

def build_boundaries():

    leading = np.zeros(D, dtype=np.int16)

    trailing = np.zeros(D, dtype=np.int16)

    longest = np.zeros(D, dtype=np.int16)

    for code, row in enumerate(BITS):

        for bit in row:

            if not bit:
                break

            leading[code] += 1

        for bit in row[::-1]:

            if not bit:
                break

            trailing[code] += 1

        run = 0

        for bit in row:

            run = run + 1 if bit else 0

            longest[code] = max(
                longest[code],
                run
            )

    valid = (
        (longest <= MAX_RUN)
        & (COUNTS <= K)
    )

    return leading, trailing, valid


LEADING, TRAILING, VALID = build_boundaries()


def boundary_table(probabilities, boundary):

    scores = np.full((8, 5), -np.inf)

    codes = np.full((8, 5), -1, dtype=np.int64)

    for count in range(8):

        for limit in range(5):

            selected = np.flatnonzero(
                VALID
                & (COUNTS == count)
                & (boundary <= limit)
                & (probabilities > 0.0)
            )

            if not len(selected):
                continue

            code = int(
                selected[np.argmax(probabilities[selected])]
            )

            scores[count, limit] = math.log(
                probabilities[code]
            )

            codes[count, limit] = code

    return scores, codes


def decode(codes):

    return tuple(
        block * B + position + 1
        for block, code in enumerate(codes)
        for position, bit in enumerate(BITS[code])
        if bit
    )


# =====================================================================
# EXACT QUANTUM DISTRIBUTION MAP
# =====================================================================

def exact_map(probabilities):

    ls, lc = boundary_table(
        probabilities[0],
        TRAILING
    )

    rs, rc = boundary_table(
        probabilities[2],
        LEADING
    )

    best_score = -math.inf

    best_codes = None

    for a, b, c in ALLOCATIONS:

        middle = np.flatnonzero(
            VALID
            & (COUNTS == b)
            & (probabilities[1] > 0.0)
        )

        if not len(middle):
            continue

        left_limit = MAX_RUN - LEADING[middle]

        right_limit = MAX_RUN - TRAILING[middle]

        scores = (
            ls[a, left_limit]
            + np.log(probabilities[1, middle])
            + rs[c, right_limit]
        )

        position = int(np.argmax(scores))

        score = float(scores[position])

        if not math.isfinite(score):
            continue

        candidate = (
            int(lc[a, left_limit[position]]),
            int(middle[position]),
            int(rc[c, right_limit[position]])
        )

        if score > best_score:

            best_score = score

            best_codes = candidate

    require(
        best_codes is not None,
        "Ne postoji dozvoljeni MAP maksimum."
    )

    combination = decode(best_codes)

    require(
        len(combination) == K
        and len(set(combination)) == K
        and min(combination) >= 1
        and max(combination) <= N,
        "Neispravna NEXT kombinacija."
    )

    require(
        all(
            combination[i + 4] - combination[i] > 4
            for i in range(K - 4)
        ),
        "NEXT ima vise od cetiri uzastopna broja."
    )

    direct = math.fsum(
        math.log(probabilities[b, code])
        for b, code in enumerate(best_codes)
    )

    require(
        abs(direct - best_score) < 1.0e-10,
        "MAP se ne slaze sa direktnim proracunom."
    )

    return combination, best_score


# =====================================================================
# PROVERA KVANTNE MEMORIJE
# =====================================================================

def check_memory():

    config = MEMORY_CONFIGURATIONS[2]

    memory = QuantumMemory(config)

    first = memory.operators[0, 0, 1]

    second = memory.operators[0, 1, 0]

    commutator = (
        first @ second
        - second @ first
    )

    require(
        np.linalg.norm(commutator) > 1.0e-12,
        "Istorijski operatori neocekivano komutiraju."
    )

    state = memory.initial.copy()

    circuit = QuantumCircuit(2)

    circuit.initialize(
        state,
        [0, 1]
    )

    for previous, observed in (
        (0, 1),
        (1, 0),
        (0, 0),
        (0, 1)
    ):

        transition = memory.transition_circuit(
            0,
            previous,
            observed
        )

        circuit.compose(
            transition,
            inplace=True
        )

        state = (
            memory.operators[0, previous, observed]
            @ state
        )

    direct = Statevector.from_instruction(
        circuit
    ).data

    require(
        abs(abs(np.vdot(direct, state)) - 1.0) < 1.0e-10,
        "Memorijska evolucija se ne slaze sa Qiskit kolom."
    )


def check_causality():

    encoded = np.zeros(
        (32, N),
        dtype=np.uint8
    )

    for row in range(len(encoded)):

        indices = (
            np.arange(K)
            + 4 * row
        ) % N

        encoded[row, indices] = 1

    modified = encoded.copy()

    modified[18:] = np.roll(
        modified[18:],
        shift=5,
        axis=1
    )

    c1, _, f1 = prepare_data(encoded)

    c2, _, f2 = prepare_data(modified)

    config = MEMORY_CONFIGURATIONS[1]

    first = QuantumMemory(config).fit(
        c1,
        f1,
        17
    )

    second = QuantumMemory(config).fit(
        c2,
        f2,
        17
    )

    require(
        np.allclose(
            first.memory,
            second.memory,
            atol=1.0e-12,
            rtol=0.0
        ),
        "Buduci rezultat utice na kvantnu memoriju."
    )

    initial = np.broadcast_to(
        first.initial,
        first.memory.shape
    )

    require(
        np.max(
            np.abs(first.memory - initial)
        ) > 1.0e-9,
        "Kvantna memorija ignorise istorijske podatke."
    )


# =====================================================================
# PROVERA ISING HAMILTONIJANA
# =====================================================================

def check_ising():

    fields = np.linspace(
        -0.3,
        0.3,
        B
    )

    interactions = np.linspace(
        -0.12,
        0.18,
        len(I)
    )

    z, zz, constant = binary_to_ising(
        fields,
        interactions
    )

    x = BITS.astype(np.float64)

    spin = 1.0 - 2.0 * x

    binary_energy = (
        -(x @ fields)
        - ((x[:, I] * x[:, J]) @ interactions)
    )

    ising_energy = (
        constant
        + spin @ z
        + (spin[:, I] * spin[:, J]) @ zz
    )

    require(
        np.allclose(
            binary_energy,
            ising_energy,
            atol=1.0e-10,
            rtol=0.0
        ),
        "QUBO i Ising energije nisu jednake."
    )


# =====================================================================
# PROVERA QAOA EVOLUCIJE
# =====================================================================

def check_qaoa():

    fields = np.linspace(
        -0.24,
        0.21,
        B
    )

    interactions = np.linspace(
        -0.09,
        0.11,
        len(I)
    )

    circuit = QuantumCircuit(B)

    for q in range(B):

        circuit.ry(
            float(THETA0 + 0.26 * fields[q]),
            q
        )

    initial = np.abs(
        Statevector.from_instruction(circuit).data
    ) ** 2

    final = quantum_qaoa(
        fields,
        interactions
    )

    for count in range(B + 1):

        selected = COUNTS == count

        require(
            abs(
                initial[selected].sum()
                - final[selected].sum()
            ) < 1.0e-9,
            "XY mixer menja masu sektora."
        )

    require(
        np.max(
            np.abs(initial - final)
        ) > 1.0e-9,
        "QAOA ne menja amplitudnu raspodelu."
    )


# =====================================================================
# PROVERA NORMALIZACIJE I MAP
# =====================================================================

def check_distribution():

    require(
        len(ALLOCATIONS) == 36,
        "Pogresan broj alokacija."
    )

    total = sum(
        math.comb(B, a)
        * math.comb(B, b)
        * math.comb(B, c)
        for a, b, c in ALLOCATIONS
    )

    require(
        total == math.comb(N, K),
        "Dekompozicija ne obuhvata sve sedmorke."
    )

    sectors = np.array([
        [
            math.comb(B, count) / D
            for count in range(8)
        ]
        for _ in range(3)
    ])

    require(
        abs(
            partition(sectors)[0]
            - math.comb(N, K) / 2 ** N
        ) < 1.0e-14,
        "Pogresna globalna normalizacija."
    )

    probabilities = np.zeros((3, D))

    choices = (
        (0, 1, 3, 7, 15, 4096, 6144, 7168),
        (0, 1, 3, 7, 15, 1025, 4096, 6144),
        (0, 1, 3, 7, 15, 17, 33, 65)
    )

    for block, options in enumerate(choices):

        probabilities[block, list(options)] = np.arange(
            1,
            len(options) + 1
        )

        probabilities[block] /= probabilities[block].sum()

    brute = -math.inf

    for codes in itertools.product(*choices):

        combination = decode(codes)

        if len(combination) != K:
            continue

        if any(
            combination[i + 4] - combination[i] == 4
            for i in range(K - 4)
        ):
            continue

        score = sum(
            math.log(probabilities[b, code])
            for b, code in enumerate(codes)
        )

        brute = max(brute, score)

    _, calculated = exact_map(probabilities)

    require(
        abs(brute - calculated) < 1.0e-10,
        "MAP se ne slaze sa kontrolnom enumeracijom."
    )


def internal_checks():

    check_memory()

    check_causality()

    check_ising()

    check_qaoa()

    check_distribution()


# =====================================================================
# JEDAN CSV
# =====================================================================

def process_dataset(path):

    print()

    print(path.name, flush=True)

    encoded = load_csv(path)

    contexts, codes, features = prepare_data(
        encoded
    )

    n = len(encoded) - 1

    train_end = int(n * 0.70)

    validation_end = int(n * 0.85)

    best_config = None

    best_nll = math.inf

    # =============================================================
    # 1. HRONOLOSKA VALIDACIJA
    # =============================================================

    for config in MEMORY_CONFIGURATIONS:

        model = fit_model(
            contexts,
            features,
            train_end,
            config
        )

        nll = score_model(
            model,
            contexts,
            codes,
            train_end,
            validation_end
        )

        if nll < best_nll:

            best_nll = nll

            best_config = config

    require(
        best_config is not None,
        "Validacija nije izabrala konfiguraciju."
    )

    print(
        f"VALIDACIJA | NLL {best_nll:.8f}",
        flush=True
    )

    # =============================================================
    # 2. NEZAVISNI TEST
    # =============================================================

    test_model = fit_model(
        contexts,
        features,
        validation_end,
        best_config
    )

    test_nll = score_model(
        test_model,
        contexts,
        codes,
        validation_end,
        n
    )

    print(
        f"TEST       | NLL {test_nll:.8f}",
        flush=True
    )

    # =============================================================
    # 3. ZAVRSNA KVANTNA EVOLUCIJA
    # =============================================================

    table, sectors, memory = fit_model(
        contexts,
        features,
        n,
        best_config
    )

    require(
        memory.transitions == n,
        "Nisu obradjeni svi istorijski prelazi."
    )

    # =============================================================
    # 4. NEXT
    # =============================================================

    selected = table[
        np.arange(3),
        contexts[-1]
    ]

    selected_sectors = sectors[
        np.arange(3),
        contexts[-1]
    ]

    normalizer = float(
        partition(selected_sectors)[0]
    )

    combination, score = exact_map(
        selected
    )

    log_probability = (
        score - math.log(normalizer)
    )

    require(
        log_probability <= 1.0e-9,
        "NEXT verovatnoca veca je od jedan."
    )

    print(
        "NEXT       | "
        + " ".join(f"{x:02d}" for x in combination),
        flush=True
    )

    if DETAILS:

        print(f"Istorijski prelazi: {n}")

        print(f"Kvantne memorije: {3 * 8 * N_FEATURES}")

        print(f"Interakcija: {best_config[0]}")

        print(f"Faza: {best_config[1]}")

        print(f"Gamma: {GAMMA}")

        print(f"Beta: {BETA}")

        print(f"Z7: {normalizer:.12e}")

        print(
            f"NEXT P: {math.exp(log_probability):.12e}"
        )

        print("ALOKACIJA RESURSA")

        for block in range(3):

            count = sum(
                block * B < number <= (block + 1) * B
                for number in combination
            )

            print(
                f"Registar {block + 1} | {count}"
            )

    data_signature = hashlib.sha256(
        encoded.tobytes()
    ).hexdigest()

    memory_signature = hashlib.sha256(
        memory.memory.tobytes()
    ).hexdigest()

    return (
        path,
        combination,
        selected,
        data_signature,
        memory_signature
    )


# =====================================================================
# PROVERA ISTIH NEXT KOMBINACIJA
# =====================================================================

def verify_duplicates(results):

    for first, second in itertools.combinations(results, 2):

        if first[1] != second[1]:
            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first[0].name)

        print(second[0].name)

        if first[3] == second[3]:

            print("Identicni ulazni podaci.")

            continue

        if first[4] == second[4]:

            print(
                "Upozorenje: razliciti podaci daju identicnu memoriju."
            )

            continue

        if np.allclose(
            first[2],
            second[2],
            atol=1.0e-13,
            rtol=1.0e-10
        ):

            print(
                "Upozorenje: skoro identicne QAOA raspodele."
            )

            continue

        require(
            exact_map(first[2])[0] == first[1],
            "Prvi MAP nije ponovljiv."
        )

        require(
            exact_map(second[2])[0] == second[1],
            "Drugi MAP nije ponovljiv."
        )

        print(
            "Razlicite kvantne memorije daju isti MAP maksimum."
        )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)

    print("Quantum QAOA Ising V2")

    print("2184 Quantum Memories | Unitary Evolution")

    print("Qiskit 3 x 13 Qubits | XY Mixer")

    print("36 Resource Allocations | Exact Global MAP")

    print(LINE, flush=True)

    files = resolve_files()

    if RUN_INTERNAL_CHECKS:

        internal_checks()

    results = []

    for path in files:

        results.append(
            process_dataset(path)
        )

    verify_duplicates(results)

    print()

    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum QAOA Ising V2
2184 Quantum Memories | Unitary Evolution
Qiskit 3 x 13 Qubits | XY Mixer
36 Resource Allocations | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.91248140
TEST       | NLL 16.88851328
NEXT       | 02 04 06 08 10 12 25

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.95497664
TEST       | NLL 16.82246669
NEXT       | 01 03 05 08 10 12 38

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.97912314
TEST       | NLL 16.95732009
NEXT       | 14 16 18 20 23 25 38

==================================================================
"""



"""
QAOA optimizaciju preko Isingovog Hamiltonijana i alokacije resursa.


Komponenta	            V1 Hybrid	                        V2 Quantum
Istorijsko učenje	    Klasično statističko	            Kvantna memorija
Hamiltonijan	        Ising	                            Ising
Optimizacija	        QAOA sa klasičnim optimizatorom	    QAOA sa unapred definisanim rasporedom uglova
Mixer	                XY	                                XY
Prediktivne amplitude	Qiskit	                            Qiskit
Klasični ML	            Da	                                Ne

Za M1 sa 16 GB RAM-a koristim dekompoziciju problema na manje kvantne registre. 
Pun 30-kubitni Statevector u dvostrukoj preciznosti zahteva 16 GiB samo za amplitude. 
Dekompozicija uvodi aproksimaciju, čiju ću preciznost proveravati.


V1 uči Isingove koeficijente iz istorijskih prelaza i klasično bira QAOA uglove. 
V2 koristi kvantnu memoriju i fiksni raspored uglova.


Dekompozicija na tri registra, pa Isingove interakcije obuhvataju parove unutar registara.
"""
