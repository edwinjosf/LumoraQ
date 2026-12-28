import pennylane as qml
import torch.nn as nn


def make_quantum_layer(n_qubits=8, n_layers=2, entangler='cnot'):
    """Angle-encoded circuit returning <Z> of every qubit.

    entangler='cnot' is BasicEntanglerLayers, used for the 4- and 8-qubit results. Its CNOT
    ring turns each measured Z into a product over most of the qubits, so the outputs shrink
    towards zero as qubits are added (about 1e-5 at 16). entangler='cz' uses the same RX
    rotations with a CZ ring. Each output then depends on three qubits at any circuit width
    (with 2 layers), so use it for 16 qubits.
    """
    if entangler not in ('cnot', 'cz'):
        raise ValueError(f"entangler must be 'cnot' or 'cz', got {entangler!r}")

    if n_qubits > 10:
        # About 7x faster per image than default.qubit at 16 qubits, same values and gradients
        dev = qml.device('lightning.qubit', wires=n_qubits)
        options = {'diff_method': 'adjoint', 'device_vjp': True}
    else:
        dev = qml.device('default.qubit', wires=n_qubits)
        options = {'diff_method': 'best'}

    @qml.qnode(dev, interface='torch', **options)
    def quantum_circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation='Y')
        if entangler == 'cnot':
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
        else:
            for layer in range(n_layers):
                for i in range(n_qubits):
                    qml.RX(weights[layer, i], wires=i)
                for i in range(n_qubits):
                    qml.CZ(wires=[i, (i + 1) % n_qubits])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {'weights': (n_layers, n_qubits)}
    return qml.qnn.TorchLayer(quantum_circuit, weight_shapes)


class VQCClassifier(nn.Module):
    def __init__(self, in_features=256, n_qubits=8, n_layers=2, n_classes=10, entangler='cnot'):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Linear(in_features, n_qubits),
            nn.BatchNorm1d(n_qubits),
            nn.Tanh()
        )
        self.qlayer = make_quantum_layer(n_qubits, n_layers, entangler)
        self.post   = nn.Linear(n_qubits, n_classes)

    def forward(self, x):
        x = self.pre(x)
        x = self.qlayer(x).to(x.dtype)   # whole batch at once; lightning returns float64
        x = self.post(x)
        return x
