"""ConvAdapter against the same PyG operator called directly, for the 53 supported operators.

The constructor arguments and the inputs of the direct calls are written by hand below and do not come from the
adapter. Both sides hold the same weights. Outputs and gradients must be equal bit for bit, on one
thread: with several, the order of the sums, hence the rounding, may change between two calls.
Run as a script to print the summary quoted in the paper.
"""
import copy

import pytest
import torch
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.nn import conv as C

from graphtoolbox.models.gnn import ConvAdapter

W, HEADS, N = 64, 4, 12


@pytest.fixture(autouse=True)
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def mlp(a, b):
    return Sequential(Linear(a, W), ReLU(), Linear(W, b))


io = dict(in_channels=W, out_channels=W)
att = dict(in_channels=W, out_channels=W // HEADS, heads=HEADS)
ONES, WEIGHT, TYPE, POS = "edge_attr", "edge_weight", "edge_type", "pos"
# operator: (constructor arguments, inputs besides x and edge_index)
NATIVE = {
    "AGNNConv": ({}, []), "APPNP": (dict(K=4, alpha=.9), [WEIGHT]), "ARMAConv": (io, [WEIGHT]),
    "AntiSymmetricConv": (dict(in_channels=W), []), "CGConv": (dict(channels=W, dim=1), [ONES]),
    "ChebConv": (dict(io, K=3), [WEIGHT]), "ClusterGCNConv": (io, []),
    "DNAConv": (dict(channels=W, heads=HEADS), [WEIGHT]), "DirGNNConv": (lambda: dict(conv=C.GCNConv(W, W)), []),
    "DynamicEdgeConv": (lambda: dict(nn=mlp(2 * W, W), k=6), []), "EGConv": (io, []),
    "EdgeConv": (lambda: dict(nn=mlp(2 * W, W)), []), "FAConv": (dict(channels=W), ["x_0"]),
    "FastRGCNConv": (dict(io, num_relations=1), [TYPE]), "FeaStConv": (dict(io, heads=HEADS), []),
    "FiLMConv": (io, [TYPE]), "GATConv": (dict(att, edge_dim=1), [ONES]), "GATv2Conv": (dict(att, edge_dim=1), [ONES]),
    "GCN2Conv": (dict(channels=W, alpha=.1), ["x_0", WEIGHT]), "GCNConv": (io, [WEIGHT]),
    "GENConv": (dict(io, edge_dim=1), [ONES]), "GINConv": (lambda: dict(nn=mlp(W, W)), []),
    "GINEConv": (lambda: dict(nn=mlp(W, W), edge_dim=1), [ONES]), "GMMConv": (dict(io, dim=1, kernel_size=5), [ONES]),
    "GPSConv": (lambda: dict(channels=W, conv=C.GCNConv(W, W), heads=HEADS), []),
    "GatedGraphConv": (dict(out_channels=W, num_layers=2), [WEIGHT]),
    "GeneralConv": (dict(io, heads=HEADS, in_edge_channels=1), [ONES]), "GraphConv": (io, [WEIGHT]),
    "GravNetConv": (dict(io, space_dimensions=4, propagate_dimensions=16, k=3), []),
    "LEConv": (io, [WEIGHT]), "LGConv": ({}, [WEIGHT]), "MFConv": (io, []),
    "MixHopConv": (dict(in_channels=W, out_channels=21, powers=[0, 1, 2]), [WEIGHT]),
    "NNConv": (lambda: dict(io, nn=mlp(1, W * W)), [ONES]), "PANConv": (dict(io, filter_size=2), []),
    "PDNConv": (dict(io, edge_dim=1, hidden_channels=W), [ONES]),
    "PNAConv": (dict(io, aggregators=["mean", "max", "sum"], scalers=["identity"], deg=torch.ones(10, dtype=torch.long),
                     edge_dim=1), [ONES]),
    "PointTransformerConv": (io, [POS]), "RGATConv": (dict(att, num_relations=1, edge_dim=1), [TYPE, ONES]),
    "RGCNConv": (dict(io, num_relations=1), [TYPE]), "ResGatedGraphConv": (dict(io, edge_dim=1), [ONES]),
    "SAGEConv": (io, []), "SGConv": (io, [WEIGHT]), "SSGConv": (dict(io, alpha=.1), [WEIGHT]),
    "SignedConv": (dict(in_channels=W, out_channels=W // 2, first_aggr=True), ["signed"]),
    "SimpleConv": ({}, [WEIGHT]), "SplineConv": (dict(io, dim=1, kernel_size=5), [ONES]),
    "SuperGATConv": (att, []), "TAGConv": (io, [WEIGHT]), "TransformerConv": (dict(att, edge_dim=1), [ONES]),
    "WLConv": ({}, ["labels"]), "WLConvContinuous": ({}, [WEIGHT]),
    "XConv": (dict(io, dim=3, kernel_size=5, hidden_channels=W), [POS, "no_edges"]),
}


def graph(seed, density):
    """Symmetric graph without self-loops, with positive weights."""
    torch.manual_seed(seed)
    A = torch.triu(torch.rand(N, N) < density, 1)
    A[torch.arange(N - 1), torch.arange(1, N)] = True
    B = torch.triu(torch.rand(N, N), 1) * A
    B = B + B.T
    ei = (B > 0).nonzero().T
    return torch.randn(N, W), torch.randn(N, W), ei, B[ei[0], ei[1]]


def direct(op, inputs, x, x0, ei, w):
    """The call that a PyG user writes for this operator."""
    E = ei.size(1)
    if inputs == ["signed"]:
        out = op(x, ei, ei)
    elif inputs == ["labels"]:                        # one-hot labels in, hashed colors out
        one_hot = torch.nn.functional.one_hot(x.argmax(-1), W).to(x.dtype)
        out = torch.nn.functional.one_hot(op(one_hot, ei) % W, W).to(x.dtype)
    elif "no_edges" in inputs:
        out = op(x, torch.zeros(N, 3))
    elif isinstance(op, C.DNAConv):
        out = op(x.unsqueeze(1), ei, edge_weight=w)            # a history of one layer
    elif isinstance(op, (C.DynamicEdgeConv, C.GravNetConv)):
        out = op(x)
    elif inputs == [POS]:
        out = op(x, torch.zeros(N, 3), ei)
    else:
        value = {ONES: torch.ones(E, 1), WEIGHT: w, TYPE: torch.zeros(E, dtype=torch.long), "x_0": x0}
        out = op(x, edge_index=ei, **{k: value[k] for k in inputs})
    return out[0] if isinstance(out, tuple) else out


def pair(name):
    kwargs, inputs = NATIVE[name]
    torch.manual_seed(1)
    adapter = ConvAdapter(getattr(C, name), W, W, heads=HEADS)
    torch.manual_seed(2)
    op = getattr(C, name)(**(kwargs() if callable(kwargs) else kwargs))
    op.load_state_dict(adapter.conv.state_dict())     # strict: same parameters, same shapes
    return adapter, op, copy.deepcopy(adapter.proj), inputs


def missing_extension(name):
    """The message of PyG when an operator needs a package that is not installed (pyg-lib, torch-sparse...)."""
    try:
        _, op, _, inputs = pair(name)
        direct(op, inputs, *graph(0, .6))
    except ImportError as e:
        return str(e)


OPERATORS = [pytest.param(name, marks=pytest.mark.skipif(bool(why), reason=str(why)))
             for name in NATIVE for why in [missing_extension(name)]]


def gaps(name, seed, density):
    """Largest absolute difference of the outputs and of the gradients."""
    adapter, op, proj, inputs = pair(name)
    x, x0, ei, w = graph(seed, density)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    a = adapter(xa, ei, x0=x0, edge_weight=w)
    b = direct(op, inputs, xb, x0, ei, w)
    b = b if proj is None else proj(b)
    assert a.shape == b.shape == (N, W) or name == "DNAConv"
    out = float((a - b).abs().max())
    if not a.requires_grad:
        return out, 0.
    target = torch.randn_like(a)
    ((a - target) ** 2).mean().backward()
    ((b - target) ** 2).mean().backward()
    ga = [xa.grad] + [p.grad for p in adapter.conv.parameters()]
    gb = [xb.grad] + [p.grad for p in op.parameters()]
    assert [g is None for g in ga] == [g is None for g in gb]
    return out, max(float((g - h).abs().max()) for g, h in zip(ga, gb) if g is not None)


def reads_weights(name):
    """Whether other edge weights change the output of the adapter."""
    adapter = pair(name)[0].eval()
    x, x0, ei, w = graph(0, .6)
    with torch.no_grad():
        return not torch.equal(adapter(x, ei, x0=x0, edge_weight=w), adapter(x, ei, x0=x0, edge_weight=w.flip(0) + .5))


def placeholder_effect(name, seeds=20):
    """Median relative change of the output when the constant edge attribute is replaced by the weights of the graph."""
    adapter, r = pair(name)[0].eval(), []
    for s in range(seeds):
        x, x0, ei, w = graph(s, 1.)
        with torch.no_grad():
            a = adapter(x, ei, x0=x0)
            b = adapter(x, ei, x0=x0, edge_attr=w[:, None])
        r.append(float((a - b).norm() / a.norm()))
    return float(torch.tensor(r).median())


CASES = [(s, d) for s in range(3) for d in (.3, 1.)]


@pytest.mark.parametrize("name", OPERATORS)
def test_adapter_equals_pyg(name):
    for seed, density in CASES:
        assert gaps(name, seed, density) == (0., 0.)


@pytest.mark.parametrize("name", OPERATORS)
def test_edge_weights_are_used_when_documented(name):
    assert reads_weights(name) == (WEIGHT in NATIVE[name][1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    res = {}
    for n in NATIVE:
        try:
            res[n] = [max(z) for z in zip(*(gaps(n, s, d) for s, d in CASES))]
        except Exception as e:
            res[n] = f"{type(e).__name__}: {str(e)[:150]}"
    print(len(res), "operators,", sum(r == [0., 0.] for r in res.values()), "equal in outputs and gradients")
    for n, r in res.items():
        if r != [0., 0.]:
            print("  ", n, r)
    for n, v in NATIVE.items():
        if ONES in v[1]:
            print(f"   constant attribute against graph weights, {n}: {placeholder_effect(n):.3f}")
    used = [n for n in NATIVE if reads_weights(n)]
    print("weights change the output:", len(used), used, "| differs from table:",
          set(used) ^ {n for n, v in NATIVE.items() if WEIGHT in v[1]})
