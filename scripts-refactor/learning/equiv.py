"""Usage: python equiv.py <path to Riemannian-Neural-Fields/scripts/learning> <path to Arxiv>

   Same path, same image, same initial weights: RNF forward_and_learn vs the Arxiv SKAModel loop."""
import sys, io, contextlib, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import learning_run as L
from ska.model import SKAModel
import ska  # attaches calculate_entropy / ska_update

K = 50
with contextlib.redirect_stdout(io.StringIO()):
    L.run(0, verbose=False)
path = L.run.paths_idx[-1]                       # the final digit-0 geodesic, held fixed here
V, E, drho, space, n_node = L.load_field()
image = L.load_image(0)
sizes = [int(n_node[p]) for p in path]

# RNF side: fixed path, fresh field, per-pass entropy increment per node
field = L.Field(n_node, path[0]); H = np.zeros(len(V)); rnf = []
W0 = [field.w_edge(s, r).clone() for s, r in zip([-1] + path[:-1], path)]
for k in range(K):
    before = H[path].copy()
    H = L.forward_and_learn(field, path, image, H, learn=True)
    if k > 0: rnf.append(H[path] - before)
rnf = np.array(rnf)                              # (K-1, nodes)

# Arxiv side: same sizes, same initial weights (transposed layout), batch of one image, train.py loop
torch.set_default_dtype(torch.float64)
m = SKAModel(input_size=784, layer_sizes=sizes, K=K)
for l, w in enumerate(W0):
    m.weights[l] = torch.nn.Parameter(w.t().clone())
x = image.reshape(1, 1, 28, 28)
m.initialize_tensors(1)
with torch.no_grad():
    for k in range(K):
        m.forward(x)
        if k > 0:
            m.calculate_entropy(); m.ska_update(x, 0.01)
        m.D_prev = [d.clone() for d in m.D]; m.Z_prev = [z.clone() for z in m.Z]
arx = np.array(m.entropy_history).T              # (K-1, layers)

print("path nodes / layer sizes:", sizes)
print("per-step entropy, shapes:", rnf.shape, arx.shape)
print("max |RNF - Arxiv| over all steps and nodes: %.3e   (largest |value| %.3f)" % (np.abs(rnf - arx).max(), np.abs(arx).max()))
wd = max(float((field.W[(s, r)] - m.weights[l].t()).abs().max()) for l, (s, r) in enumerate(zip([-1] + path[:-1], path)))
bd = max(float((field.b[p] - m.biases[l]).abs().max()) for l, p in enumerate(path))
print("max |W diff| after %d steps: %.3e   max |b diff|: %.3e" % (K, wd, bd))
