import warnings

import torch
from torch_geometric.nn import GATConv, TransformerConv, GCNConv, SAGEConv
from inspect import signature
from einops import rearrange
from torch_geometric.nn.models.deepgcn import DeepGCNLayer

import torch.nn as nn
from torch_geometric.nn import (
    APPNP, ChebConv, GatedGraphConv, MixHopConv, GCN2Conv,
    DirGNNConv, GravNetConv, NNConv, EdgeConv, DNAConv, SignedConv
)
from torch_geometric.nn.conv import WLConv

from graphtoolbox.utils.reproducibility import records_arguments

# Convolutions whose C++ kernels only support CPU (torch-cluster kNN, torch-sparse ops).
# ConvAdapter keeps these on CPU permanently so autograd is never broken by device moves.
_CPU_ONLY_CONVS = {"DynamicEdgeConv", "SplineConv", "PANConv", "XConv", "GravNetConv"}

def _mlp(ch_in, ch_out, hidden=None, act=nn.ReLU, last_act=False):
    hidden = hidden or max(ch_in, ch_out)
    layers = [nn.Linear(ch_in, hidden), act()]
    layers += [nn.Linear(hidden, ch_out)]
    if last_act:
        layers += [act()]
    return nn.Sequential(*layers)

def takes_batch(model) -> bool:
    """Whether ``forward`` accepts ``batch``, the graph of each node."""
    p = signature(model.forward).parameters
    return "batch" in p or any(q.kind is q.VAR_KEYWORD for q in p.values())


def attention_per_graph(edge_index, weights, num_graphs, nodes_per_graph):
    """Match the attention weights of a batch to the edges of each of its graphs.

    Attention convolutions may reorder the edges they receive: GATConv and GATv2Conv
    remove the self-loops of their input and append new ones after every other edge
    of the batch. Each weight is therefore matched to its edge through the edge_index
    that the convolution returns, never by position.

    Parameters
    ----------
    edge_index : torch.Tensor
        [2, E_total] edge index returned by the convolution, in batch numbering.
    weights : torch.Tensor
        [E_total, H] (or [E_total]) attention weights, in the order of ``edge_index``.
    num_graphs : int
        Number of graphs in the batch. Every graph has ``nodes_per_graph`` nodes,
        numbered consecutively as in a PyG batch, and the same edge set.
    nodes_per_graph : int
        Number of nodes per graph.

    Returns
    -------
    tuple of (torch.Tensor, torch.Tensor)
        Local edge index [2, E] of the first graph, and the weights [B, E, H] of
        every graph in that edge order.
    """
    if weights.dim() == 1:
        weights = weights.unsqueeze(-1)
    src, dst = edge_index.to(weights.device)
    graph = dst // nodes_per_graph
    s_loc, d_loc = src - graph * nodes_per_graph, dst - graph * nodes_per_graph
    first = graph == 0
    base = torch.stack([s_loc[first], d_loc[first]])
    E = base.size(1)
    lookup = torch.full((nodes_per_graph * nodes_per_graph,), -1, dtype=torch.long, device=weights.device)
    lookup[base[0] * nodes_per_graph + base[1]] = torch.arange(E, device=weights.device)
    pos = lookup[s_loc * nodes_per_graph + d_loc]
    slot = graph * E + pos
    if (graph >= num_graphs).any() or (pos < 0).any() or slot.numel() != num_graphs * E \
            or torch.bincount(slot, minlength=num_graphs * E).max() != 1:
        raise ValueError("the graphs of the batch do not share one edge set; "
                         "attention cannot be matched graph by graph")
    out = weights.new_empty((num_graphs * E, weights.size(-1)))
    out[slot] = weights
    return base.cpu(), out.view(num_graphs, E, -1)


# Options of the adapter itself. They are accepted for the convolutions that use them.
_EDGE_DIM_CONVS = {"CGConv", "GMMConv", "GeneralConv", "SplineConv", "NNConv"}
_RESERVED_KWARGS = {"in_channels", "out_channels", "channels"}


def resolve_heads(heads, conv_kwargs):
    """Head count given by the ``heads`` argument or by ``conv_kwargs['heads']``."""
    asked = (conv_kwargs or {}).get("heads")
    if asked is None:
        return heads
    if heads not in (1, asked):
        raise ValueError(f"heads={heads} contradicts conv_kwargs['heads']={asked}")
    return asked


def _user_conv_kwargs(conv_class, base_kwargs):
    """Constructor arguments requested by the user; unknown names raise a TypeError."""
    name = conv_class.__name__
    accepted = set()
    for cls in conv_class.__mro__:
        if cls in (nn.Module, object):
            break
        params = signature(cls.__init__).parameters
        accepted |= {k for k, p in params.items()
                     if k != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
        # Without **kwargs the arguments of the parent class cannot be reached.
        if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
            break
    out, unknown = {}, []
    for key, value in base_kwargs.items():
        if key == "heads" and "heads" in accepted:
            continue                                  # see resolve_heads
        if key in _RESERVED_KWARGS:
            raise TypeError(f"conv_kwargs[{key!r}] is set by GraphToolbox and cannot be passed")
        if key == "edge_dim" and name in _EDGE_DIM_CONVS:
            continue                                  # read by the adapter
        if key in accepted:
            out[key] = value
        elif key == "add_self_loops" and not value:
            continue                                  # nothing to switch off
        else:
            unknown.append(key)
    if unknown:
        raise TypeError(f"{name} does not accept conv_kwargs {sorted(unknown)}; "
                        f"accepted: {sorted(accepted - _RESERVED_KWARGS)}")
    return out


class ConvAdapter(nn.Module):
    """Wraps any PyG convolution for use inside ``myGNN``.

    Handles argument introspection (only passes kwargs accepted by the conv),
    optional attention capture via ``last_attention``, output projection for
    convolutions whose output dimension differs from ``in_dim``, and special
    cases such as ``WLConv``, ``DNAConv``, ``SignedConv``, and ``FAConv``.

    CPU-pinned convolutions
    -----------------------
    A small set of convolutions rely on ``torch-cluster`` or ``torch-sparse``
    C++ kernels that only run on CPU (``DynamicEdgeConv``, ``GravNetConv``,
    ``PANConv``, ``XConv``).  ``ConvAdapter`` keeps these permanently on CPU
    by overriding ``_apply`` so that ``model.to(device)`` never moves them.
    During the forward pass their inputs are transferred to CPU automatically
    and the output is moved back to the model device, so the rest of the
    network is unaffected.

    Parameters
    ----------
    conv_class : type
        A ``torch_geometric.nn.conv`` class (not an instance).
    in_dim : int
        Input feature dimension (and expected output dimension).
    hidden_channels : int
        Hidden size used when the conv needs an explicit ``hidden_channels``
        constructor argument.
    heads : int, optional
        Number of attention heads (default 1).
    base_kwargs : dict, optional
        Extra keyword arguments forwarded to the conv constructor. They override the
        defaults of the adapter (``K=4, alpha=0.9`` for ``APPNP``, ``K=3`` for
        ``ChebConv``, ``num_layers=2`` for ``GatedGraphConv``...). A name that the
        convolution does not accept raises a ``TypeError``.
    """

    def __init__(self, conv_class, in_dim, hidden_channels, heads=1, base_kwargs=None):
        super().__init__()
        base_kwargs = dict(base_kwargs or {})
        user_kwargs = _user_conv_kwargs(conv_class, base_kwargs)
        heads = resolve_heads(heads, base_kwargs)
        self.conv_class = conv_class
        self.in_dim = in_dim
        self.hidden_channels = hidden_channels
        self.heads = heads
        # For multi-head convs, dimension spanned by the concatenated heads
        # (heads * per_head). Set below; drives the remainder projection.
        self._attn_concat_dim = None
        name = conv_class.__name__

        try:
            ctor_params = set(signature(conv_class).parameters.keys())
        except Exception:
            ctor_params = set()

        kwargs = {}
        supports_heads = "heads" in ctor_params
        supports_concat = "concat" in ctor_params

        # FusedGATConv uses *args/**kwargs and inherits GATConv; inject dims manually
        if name == "FusedGATConv":
            h = self.heads
            kwargs["in_channels"] = in_dim
            if h > 0 and (in_dim % h) == 0:
                kwargs["out_channels"] = in_dim // h
                kwargs["concat"] = True
            else:
                kwargs["out_channels"] = in_dim
                kwargs["concat"] = False
            kwargs["heads"] = h
            kwargs["add_self_loops"] = False  # FusedGATConv does not support self-loops

        # --- dimension policy ---
        if "channels" in ctor_params:
            kwargs["channels"] = in_dim
        if "in_channels" in ctor_params:
            kwargs["in_channels"] = in_dim
        if "out_channels" in ctor_params:
            if supports_heads and supports_concat and base_kwargs.get("concat", True) and self.heads and self.heads > 0:
                # "Attention Is All You Need" convention: the latent width in_dim
                # is split across heads (per_head = in_dim // heads) and the heads
                # are concatenated, so total width stays in_dim rather than growing
                # to in_dim * heads. When in_dim is not a multiple of heads the
                # concatenation spans heads * per_head and the remaining dimensions
                # are restored by a projection (PyG heads all share one out_channels,
                # so a literally larger last head is not expressible), which keeps
                # arbitrary latent widths available.
                per_head = in_dim // self.heads
                if per_head == 0:
                    # More heads than latent dimensions: fall back to a single
                    # full-width head (averaged) so the layer still runs.
                    kwargs["out_channels"] = in_dim
                    kwargs["concat"] = False
                else:
                    kwargs["out_channels"] = per_head
                    kwargs["concat"] = True
                    self._attn_concat_dim = per_head * self.heads
            else:
                # keep feature size unchanged across layers
                if name == "MixHopConv":
                    _powers = base_kwargs.get("powers", [0, 1, 2])
                    _n = len(_powers)
                    kwargs["out_channels"] = max(1, in_dim // _n)
                elif name == "SignedConv":
                    # first_aggr=True: output is 2*out_channels; halve to land on in_dim
                    kwargs["out_channels"] = max(1, in_dim // 2)
                else:
                    kwargs["out_channels"] = in_dim
        if supports_heads:
            kwargs["heads"] = self.heads
        if "cached" in ctor_params:
            kwargs["cached"] = False
        if "add_self_loops" in ctor_params and name != "FusedGATConv":
            kwargs["add_self_loops"] = base_kwargs.get("add_self_loops", True)
        if "edge_dim" in ctor_params:
            kwargs["edge_dim"] = base_kwargs.get("edge_dim", 1)

        # --- specific layer defaults ---
        if conv_class is APPNP:
            kwargs.update({"K": 4, "alpha": 0.9})
        if conv_class is ChebConv and "K" in ctor_params:
            kwargs["K"] = 3
        if conv_class is GatedGraphConv and "num_layers" in ctor_params:
            kwargs["num_layers"] = 2
            if "out_channels" in ctor_params:
                kwargs["out_channels"] = in_dim
        if conv_class is MixHopConv:
            _powers = base_kwargs.get("powers", [0, 1, 2])
            kwargs.setdefault("powers", _powers)
        if conv_class is GCN2Conv and "alpha" in ctor_params:
            kwargs.setdefault("alpha", 0.1)
        if name == "SSGConv" and "alpha" in ctor_params:
            kwargs.setdefault("alpha", 0.1)
        if name == "CGConv":
            # CGConv requires 'dim' to match edge_attr size (not node feature size)
            kwargs["dim"] = base_kwargs.get("dim", base_kwargs.get("edge_dim", 1))
        if name == "GPSConv":
            # provide an instantiated base message-passing conv
            kwargs["conv"] = GCNConv(in_dim, in_dim)
        if name == "PANConv":
            kwargs["filter_size"] = 2
        if name == "PDNConv":
            kwargs["hidden_channels"] = in_dim
        if conv_class is DirGNNConv and "conv" in ctor_params:
            kwargs["conv"] = GCNConv(in_dim, in_dim)  # must be an instance
        if conv_class is GravNetConv:
            kwargs.setdefault("space_dimensions", min(4, max(2, in_dim)))
            kwargs.setdefault("propagate_dimensions", min(in_dim, 16))
            kwargs.setdefault("k", 3)

        # Relational convolutions default to one relation.
        if name in ("RGCNConv", "FastRGCNConv", "RGATConv") and "num_relations" in ctor_params:
            kwargs["num_relations"] = int(base_kwargs.get("num_relations", 1))

        # --- convolutions requiring extra constructor arguments ---
        if name == "DynamicEdgeConv" and "nn" in ctor_params:
            kwargs["nn"] = _mlp(2 * in_dim, in_dim, hidden=in_dim)
            kwargs.setdefault("k", 6)
        if name == "GMMConv" and "dim" in ctor_params:
            kwargs.setdefault("dim", base_kwargs.get("edge_dim", 1))
            kwargs.setdefault("kernel_size", 5)
        if name == "GeneralConv" and "in_edge_channels" in ctor_params:
            kwargs.setdefault("in_edge_channels", base_kwargs.get("edge_dim", 1))
        if name == "PNAConv" and "aggregators" in ctor_params:
            kwargs.setdefault("aggregators", ["mean", "max", "sum"])
            kwargs.setdefault("scalers", ["identity"])
            if "deg" not in kwargs and "deg" not in base_kwargs:
                kwargs["deg"] = torch.ones(10, dtype=torch.long)
        if name == "SplineConv" and "dim" in ctor_params:
            kwargs.setdefault("dim", base_kwargs.get("edge_dim", 1))
            kwargs.setdefault("kernel_size", 5)
        if name == "XConv" and "dim" in ctor_params:
            kwargs.setdefault("dim", 3)
            kwargs.setdefault("kernel_size", 5)
            kwargs.setdefault("hidden_channels", in_dim)

        # constructor-MLPs
        if conv_class is NNConv:
            oc = kwargs.get("out_channels", in_dim)
            w_out = in_dim * oc
            nn_edge = _mlp(base_kwargs.get("edge_dim", 1), w_out, hidden=in_dim)
            kwargs["nn"] = nn_edge
        if conv_class is EdgeConv and "nn" in ctor_params:
            kwargs["nn"] = _mlp(2 * in_dim, in_dim, hidden=in_dim)

        # For GIN/GINE provide MLPs
        if name in ("GINConv", "GINEConv") and "nn" in ctor_params:
            kwargs["nn"] = _mlp(in_dim, kwargs.get("out_channels", in_dim), hidden=in_dim)
        if name == "SignedConv" and "first_aggr" in ctor_params:
            kwargs.setdefault("first_aggr", True)

        # The arguments of the user override the defaults above. ``concat=True`` is the
        # default, and is given up when there are more heads than latent dimensions.
        kwargs.update({k: v for k, v in user_kwargs.items() if not (k == "concat" and v)})

        # instantiate convolution
        self.conv = conv_class(**kwargs)
        self.capture_attention = False
        self.last_attention = None

        # Convolutions whose output dim differs from in_dim: project back
        if name == "MixHopConv":
            _powers = kwargs.get("powers", base_kwargs.get("powers", [0, 1, 2]))
            _n = len(_powers)
            _oc = kwargs.get("out_channels", max(1, in_dim // _n))
            actual_out = _n * _oc
            self.proj = nn.Linear(actual_out, in_dim) if actual_out != in_dim else None
        elif name == "SignedConv":
            # first_aggr=True: actual output is 2*out_channels
            _oc = kwargs.get("out_channels", max(1, in_dim // 2))
            actual_out = 2 * _oc
            self.proj = nn.Linear(actual_out, in_dim) if actual_out != in_dim else None
        elif self._attn_concat_dim is not None and self._attn_concat_dim != in_dim:
            # Heads do not evenly tile in_dim: restore the exact latent width.
            self.proj = nn.Linear(self._attn_concat_dim, in_dim)
        else:
            self.proj = None

        try:
            self._forward_params = set(signature(self.conv.forward).parameters.keys())
        except Exception:
            self._forward_params = set()
        # Edge inputs that change the output. FAConv drops the weights when it normalizes them itself.
        self.reads_edge_weight = "edge_weight" in self._forward_params and not (
            type(self.conv).__name__ == "FAConv" and getattr(self.conv, "normalize", False))
        self.reads_edge_attr = "edge_attr" in self._forward_params

    def _apply(self, fn, recurse=True):
        # PyTorch routes both .to(device) and .cuda() through _apply().
        # For CPU-only convolutions we temporarily remove self.conv from _modules
        # so that fn (which may be a device transfer) is never applied to it.
        if type(self.conv).__name__ in _CPU_ONLY_CONVS:
            _conv = self._modules.pop('conv')
            super()._apply(fn, recurse=recurse)
            self._modules['conv'] = _conv
            return self
        return super()._apply(fn, recurse=recurse)

    def forward(self, x, edge_index, x0=None, **tensors):
        # DNAConv expects x: [N, L, C]; fallback to L=1 if given [N, C]
        if isinstance(self.conv, DNAConv) and x.dim() == 2:
            x = x.unsqueeze(1)

        # WLConv requires 1D integer labels; convert float features to one-hot then back
        if isinstance(self.conv, WLConv):
            idx = x.argmax(dim=-1) if x.dim() > 1 else x.long()
            x_one_hot = torch.zeros_like(x if x.dim() > 1 else x.unsqueeze(-1).expand(-1, self.in_dim))
            x_one_hot.scatter_(1, idx.unsqueeze(1), 1.0)
            out_long = self.conv(x_one_hot, edge_index)          # [N] long hash
            out_float = torch.zeros(out_long.size(0), self.in_dim, device=x.device)
            out_float.scatter_(1, (out_long % self.in_dim).unsqueeze(1), 1.0)
            return out_float

        call = {"x": x}
        if "edge_index" in self._forward_params:
            call["edge_index"] = edge_index
        elif "hyperedge_index" in self._forward_params:
            call["hyperedge_index"] = edge_index

        # common optional tensors
        for key in ("edge_weight", "edge_attr", "pos", "batch", "edge_type", "pseudo", "normal"):
            if key in self._forward_params and tensors.get(key) is not None:
                call[key] = tensors[key]

        # FAConv with normalize=True internally runs gcn_norm and asserts edge_weight is None
        if type(self.conv).__name__ == "FAConv" and getattr(self.conv, "normalize", False):
            call.pop("edge_weight", None)

        E = edge_index.size(1)
        dev = x.device

        # CPU-only convolutions are pinned to CPU (see to() override).
        # We just need to ferry tensors to CPU before the call and bring output back.
        _run_on_cpu = type(self.conv).__name__ in _CPU_ONLY_CONVS and dev.type != "cpu"

        # dummies where required
        dummy_dev = torch.device("cpu") if _run_on_cpu else dev
        if "pos" in self._forward_params and "pos" not in call:
            call["pos"] = torch.zeros(x.size(0), 3, device=dummy_dev)
        if "normal" in self._forward_params and "normal" not in call:
            call["normal"] = torch.zeros(x.size(0), 3, device=dummy_dev)
        if "edge_type" in self._forward_params and "edge_type" not in call:
            call["edge_type"] = torch.zeros(E, dtype=torch.long, device=dummy_dev)
        if "pseudo" in self._forward_params and "pseudo" not in call:
            dim = getattr(self.conv, "dim", 3)
            call["pseudo"] = torch.zeros(E, dim, device=dummy_dev)
        if "x_0" in self._forward_params and x0 is not None:
            call["x_0"] = x0

        # Some convs hard-require edge_attr; provide a safe default
        # Note: SignedConv is excluded - it uses pos/neg_edge_index, not edge_attr
        needs_edge_attr = isinstance(self.conv, (TransformerConv, NNConv)) or \
                          ("edge_attr" in self._forward_params and "edge_attr" not in call)
        if needs_edge_attr and "edge_attr" not in call:
            ed = getattr(self.conv, "edge_dim", 1)
            call["edge_attr"] = torch.ones(E, ed, device=dummy_dev)

        # SignedConv uses pos/neg edge indices instead of edge_index
        if isinstance(self.conv, SignedConv):
            call.pop("edge_index", None)
            call.pop("edge_attr", None)
            call["pos_edge_index"] = edge_index
            call["neg_edge_index"] = edge_index

        # Move input tensors to CPU. Conv parameters are already there (see to() override).
        if _run_on_cpu:
            call = {k: v.contiguous().cpu() if isinstance(v, torch.Tensor) else v
                    for k, v in call.items()}

        # --- attention capture ---
        supports_attention = "return_attention_weights" in self._forward_params
        self.last_attention = None
        if self.capture_attention and supports_attention:
            out, attn = self.conv(**{**call, "return_attention_weights": True})
            if isinstance(attn, tuple) and len(attn) == 2:
                ei, aw = attn
                self.last_attention = (ei.detach().cpu(), aw.detach().cpu())
            else:
                self.last_attention = (None, torch.as_tensor(attn).detach().cpu())
        else:
            out = self.conv(**call)
            # Some convs (e.g. PANConv) return (node_features, auxiliary). Keep only the tensor
            if isinstance(out, tuple):
                out = out[0]

        # Move output back to the original device (conv stays on CPU permanently)
        if _run_on_cpu and isinstance(out, torch.Tensor):
            out = out.to(dev)

        if self.proj is not None:
            out = self.proj(out)
        return out

class myGNN(nn.Module):
    @records_arguments
    def __init__(
        self,
        in_channels: int,
        num_layers: int,
        hidden_channels: int,
        out_channels: int,
        conv_class=GATConv,
        conv_kwargs=None,
        heads=1,
        edge_weight_as_attr=False,
        **kwargs
    ):
        super().__init__()
        self.conv_class = conv_class
        self.conv_kwargs = conv_kwargs or {}
        self.heads = heads = resolve_heads(heads, self.conv_kwargs)
        # When True, the scalar edge weights are also passed as a one-dimensional
        # edge attribute to the convolutions that take one (GATConv, GATv2Conv,
        # TransformerConv, ...), which otherwise receive a constant attribute.
        self.edge_weight_as_attr = edge_weight_as_attr
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers

        # The residual tower runs at a fixed latent width. Following the
        # "Attention Is All You Need" convention, multi-head convolutions split
        # this width across their heads (per-head = hidden // heads) instead of
        # widening the model to hidden * heads, so the head count no longer
        # inflates capacity or compute. Non-attention convolutions are unaffected,
        # since block_dim already equalled hidden_channels for them.
        block_dim = self.hidden_channels
        self.node_encoder = nn.Linear(in_channels, block_dim)
        self.layers = nn.ModuleList()

        for _ in range(num_layers):
            conv = ConvAdapter(conv_class, in_dim=block_dim,
                               hidden_channels=self.hidden_channels,
                               heads=heads, base_kwargs=self.conv_kwargs)
            norm = nn.LayerNorm(block_dim)
            act = nn.ReLU(inplace=True)
            self.layers.append(DeepGCNLayer(conv=conv, norm=norm, act=act, block="res+"))

        self.norm_final = nn.LayerNorm(block_dim)
        self.fc = nn.Linear(block_dim, out_channels)

    def _warn_ignored_weights(self, edge_index, edge_weight, edge_attr):
        """Warn once when the weights differ between edges and no layer reads them."""
        if edge_weight is None or getattr(self, "_weights_warned", False):
            return
        adapter = self.layers[0].conv if len(self.layers) else None
        if adapter is None or adapter.reads_edge_weight or (adapter.reads_edge_attr and edge_attr is not None):
            return
        w = edge_weight.detach().reshape(-1)[edge_index[0] != edge_index[1]]
        if w.numel() and bool(w.max() > w.min()):
            self._weights_warned = True
            fix = ("Pass edge_weight_as_attr=True to use them." if adapter.reads_edge_attr
                   else "This convolution has no input for them.")
            warnings.warn(f"{self.conv_class.__name__} ignores the edge weights of the graph and reads only which "
                          f"edges exist. {fix}", UserWarning, stacklevel=2)

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None, return_attention=False, **kwargs):
        batch_vec = kwargs.get("batch", None)
        # Relation index per edge for relational convolutions.
        edge_type = kwargs.get("edge_type", None)
        if edge_type is not None:
            edge_type = edge_type.to(device=edge_index.device, dtype=torch.long)
            if edge_type.shape != (edge_index.size(1),):
                raise ValueError("edge_type must have one entry per edge")
            num_relations = int(self.conv_kwargs.get("num_relations", 1))
            relational = self.conv_class.__name__ in ("RGCNConv", "FastRGCNConv", "RGATConv")
            if relational and edge_type.numel() and (edge_type.min() < 0 or edge_type.max() >= num_relations):
                raise ValueError(f"edge_type must lie in [0, {num_relations}); "
                                 "set conv_kwargs={'num_relations': ...}")
        if x.dim() == 3:
            # Rare case: user still passes [N,B,F]
            N_per_graph, B, _ = x.shape
            x = rearrange(x, "n b c -> (b n) c")
            if batch_vec is None:
                batch_vec = torch.arange(B).repeat_interleave(N_per_graph).to(x.device)
        else:
            # Standard PyG: x is already [BN, C], so deduce info from batch vector
            if batch_vec is None:
                # FALLBACK: treat as one big graph (incompatible with attention aggregation)
                B = 1
                N_per_graph = x.shape[0]
                batch_vec = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            else:
                B = int(batch_vec.max().item()) + 1
                N_per_graph = (batch_vec == 0).sum().item()
        # Attention is matched graph by graph. When no batch vector is passed, the
        # number of graphs comes from ``num_graphs`` (or ``batch_size``) and the batch
        # vector itself is left untouched so that the forward pass is unchanged.
        if return_attention and B == 1:
            n_graphs = kwargs.get("num_graphs") or kwargs.get("batch_size")
            if n_graphs and x.shape[0] % int(n_graphs) == 0:
                B, N_per_graph = int(n_graphs), x.shape[0] // int(n_graphs)

        if edge_attr is None and self.edge_weight_as_attr and edge_weight is not None:
            edge_attr = edge_weight.to(torch.float32).view(-1, 1)
        self._warn_ignored_weights(edge_index, edge_weight, edge_attr)

        x = self.node_encoder(x)
        x0 = x  # for DeepGCN residuals

        if return_attention:
            attentions = {
                "first_graph": [],  # list of (E_layer, heads)
                "mean": [],         # list of (E_layer, heads)
                "std": [],          # list of (E_layer, heads)
                "per_graph": [],    # list of (B, E_layer, heads)
                "edge_index": [],   # list of (2, E_layer), local numbering
            }

        for layer in self.layers:
            conv_adapter = layer.conv
            conv_adapter.capture_attention = bool(return_attention)

            out = layer(
                x, edge_index,
                edge_weight=edge_weight,
                edge_attr=edge_attr,
                edge_type=edge_type,
                x0=x0,
                batch=batch_vec
            )
            x = out

            if return_attention and conv_adapter.last_attention is not None:
                ei, aw = conv_adapter.last_attention
                if ei is None:
                    warnings.warn(f"{self.conv_class.__name__} returns attention without its edge index; "
                                  "the weights of this layer cannot be matched to edges and are skipped")
                    continue
                # ei: [2, E_total] as returned by the convolution, aw: [E_total, heads]
                base, per_graph = attention_per_graph(ei, aw.detach().cpu(), B, N_per_graph)
                attentions["per_graph"].append(per_graph)
                attentions["edge_index"].append(base)
                attentions["first_graph"].append(per_graph[0])
                attentions["mean"].append(per_graph.mean(dim=0))
                attentions["std"].append(per_graph.std(dim=0) if B > 1 else torch.zeros_like(per_graph[0]))

        x = self.layers[0].act(self.norm_final(x))
        x = self.fc(x)
        return (x, attentions) if return_attention else x
    
class GatedMultiConvGNN(nn.Module):
    """K parallel myGNN branches with a learned per-node gating network.

    The gate is conditioned on node features (e.g. calendar, region,
    temperature) and produces a per-node softmax distribution over branches.
    Branch outputs are combined by a weighted sum, giving the model
    input-conditioned adaptivity without online learning.

    Parameters
    ----------
    in_channels : int
        Number of input node features.
    hidden_channels : int
        Hidden dimension shared across all branches.
    out_channels : int
        Output dimension per node (e.g. forecast horizon).
    conv_classes : list[type]
        Ordered list of PyG convolution classes, one branch per class.
    num_layers : int, optional
        Number of conv layers per branch (default: 2).
    gate_hidden : int, optional
        Hidden size of the 2-layer gate MLP (default: 64).
    gate_feat_indices : list[int] or None, optional
        Indices into the feature vector to use as gate input.
        ``None`` (default) uses the full feature vector.
    conv_kwargs_list : list[dict or None] or None, optional
        Per-branch extra kwargs forwarded to ``myGNN`` (default: all None).
    """

    @records_arguments
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        conv_classes: list,
        num_layers: int = 2,
        gate_hidden: int = 64,
        gate_feat_indices=None,
        conv_kwargs_list=None,
    ):
        super().__init__()
        K = len(conv_classes)
        conv_kwargs_list = conv_kwargs_list or [None] * K

        self.branches = nn.ModuleList([
            myGNN(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                out_channels=out_channels,
                num_layers=num_layers,
                conv_class=cls,
                conv_kwargs=kw or {},
            )
            for cls, kw in zip(conv_classes, conv_kwargs_list)
        ])

        gate_in = len(gate_feat_indices) if gate_feat_indices is not None else in_channels
        self.gate = nn.Sequential(
            nn.Linear(gate_in, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, K),
        )

        self.gate_feat_indices = gate_feat_indices
        self.K = K
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.out_channels = out_channels

    def forward(self, x, edge_index, edge_weight=None, return_attention=False, **kwargs):
        gate_feats = x[:, self.gate_feat_indices] if self.gate_feat_indices is not None else x
        w = torch.softmax(self.gate(gate_feats), dim=-1)              # [N, K]
        branch_outs = torch.stack(
            [b(x, edge_index, edge_weight=edge_weight, batch=kwargs.get("batch")) for b in self.branches],
            dim=-1,
        )                                                               # [N, out_channels, K]
        out = (branch_outs * w.unsqueeze(1)).sum(-1)                   # [N, out_channels]
        if return_attention:
            return out, w
        return out


class AdditiveGraphModel(nn.Module):
    r"""
    Additive Graph Model (GAM-like GNN).

    This model builds per-feature-group encoders and then applies one shared GNN
    backbone over a block-diagonal expansion of the original graph (one disjoint
    copy per feature group). The final per-node prediction is the average of
    group-wise outputs plus a learnable bias.

    Mathematical form
    -----------------
    :math:`h_g = \mathrm{Encoder}_g(x_g)`, :math:`y_g = \mathrm{GNN}(h_g, \mathcal{G})`,
    :math:`\hat{y} = b + \frac{1}{|G|} \sum_{g \in G} y_g`.

    Key points
    ----------
    - Single shared backbone over disjoint copies improves stability.
    - Avoids repeated backbone calls (prevents exploding activations).
    - Provides additive interpretability via ``group_outputs``.

    Parameters
    ----------
    feature_group_dims : dict[str, int]
        Mapping group name -> input feature dimension.
    num_layers : int
        Number of GNN layers in the shared backbone.
    hidden_channels : int
        Hidden dimension used by encoders and backbone.
    out_channels : int
        Output dimension per node.
    conv_class : type, optional
        PyG convolution class (default: ``GCNConv``).
    conv_kwargs : dict, optional
        Extra keyword arguments forwarded to the convolution constructor.

    Attributes
    ----------
    group_names : list[str]
        Ordered list of feature group names.
    num_groups : int
        Number of feature groups.
    encoders : nn.ModuleDict
        Per-group MLP encoders producing hidden representations.
    gnn_branch : myGNN
        Shared GNN backbone applied to concatenated group embeddings.
    bias : torch.nn.Parameter
        Learnable scalar bias added to predictions.
    group_index_map : dict[str, slice]
        Slices locating each group inside the concatenated feature tensor.
    """
    @records_arguments
    def __init__(
        self,
        feature_group_dims: dict,
        num_layers: int,
        hidden_channels: int,
        out_channels: int,
        conv_class=None,
        conv_kwargs=None,
        **kwargs,
    ):
        super().__init__()

        if conv_class is None:
            conv_class = GCNConv
        conv_kwargs = conv_kwargs or {}

        self.feature_group_dims = feature_group_dims
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.out_channels = out_channels
        self.heads = conv_kwargs.get("heads", 1)
        self.group_names = list(feature_group_dims.keys())
        self.num_groups = len(self.group_names)

        self.encoders = nn.ModuleDict()
        for gname, dim in feature_group_dims.items():
            self.encoders[gname] = nn.Sequential(
                nn.Linear(dim, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
            )

        self.gnn_branch = myGNN(
            in_channels=hidden_channels,
            num_layers=num_layers,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            conv_class=conv_class,
            conv_kwargs=conv_kwargs,
        )

        self.bias = nn.Parameter(torch.zeros(1))

        self.group_index_map = {}
        offset = 0
        for gname, dim in feature_group_dims.items():
            self.group_index_map[gname] = slice(offset, offset + dim)
            offset += dim

    def group_output(self, group: str, x: torch.Tensor, edge_index: torch.Tensor,
                     edge_weight: "torch.Tensor | None" = None, batch: "torch.Tensor | None" = None) -> torch.Tensor:
        """
        Output of one feature group, before the average over groups and the bias.

        The prediction of the model is ``bias + mean_g group_output(g, ...)`` in scaled
        target units. ``x`` holds all input features; only the columns of ``group`` are read.

        :param group: Name of the feature group.
        :param x: Node features [N, F] (several graphs may be stacked block-diagonally).
        :param edge_index: Edge index [2, E] matching ``x``.
        :param edge_weight: Optional edge weights [E].
        :param batch: Graph of each node [N], needed by the operators that search neighbours when graphs are stacked.
        :returns: Group output [N, out_channels].
        """
        h = self.encoders[group](x[:, self.group_index_map[group]])
        y = self.gnn_branch(h, edge_index, edge_weight=edge_weight, batch=batch, return_attention=False)
        return y.unsqueeze(-1) if y.dim() == 1 else y

    @staticmethod
    def _repeat_edge_index(edge_index: torch.Tensor, num_nodes: int, repeats: int, device=None):
        """
        Create a block-diagonal edge_index with ``repeats`` disjoint copies of the graph.

        Each copy is shifted by ``k * num_nodes`` in node indices.

        :param edge_index: Base edge index [2, E].
        :type edge_index: torch.Tensor
        :param num_nodes: Number of nodes in the original graph.
        :type num_nodes: int
        :param repeats: Number of disjoint copies.
        :type repeats: int
        :param device: Optional device for the output tensor.
        :type device: torch.device | str | None
        :returns: Expanded edge index [2, repeats * E].
        :rtype: torch.Tensor
        """
        if edge_index is None:
            return None

        edge_index = edge_index.to(device)
        row, col = edge_index
        all_rows = []
        all_cols = []

        for k in range(repeats):
            offset = k * num_nodes
            all_rows.append(row + offset)
            all_cols.append(col + offset)

        row_big = torch.cat(all_rows, dim=0)
        col_big = torch.cat(all_cols, dim=0)
        return torch.stack([row_big, col_big], dim=0)

    @staticmethod
    def _repeat_edge_weight(edge_weight: torch.Tensor, repeats: int, device=None):
        """
        Repeat edge weights for block-diagonal expansion.

        :param edge_weight: Edge weights [E].
        :type edge_weight: torch.Tensor
        :param repeats: Number of repetitions.
        :type repeats: int
        :param device: Optional device.
        :type device: torch.device | str | None
        :returns: Concatenated edge weights [repeats * E] or None.
        :rtype: torch.Tensor | None
        """
        if edge_weight is None:
            return None
        edge_weight = edge_weight.to(device)
        return edge_weight.repeat(repeats)

    def forward(
        self,
        x,
        edge_index,
        edge_weight=None,
        mask=None,  # kept for API compatibility, unused
        return_attention: bool = False,
        return_group_outputs: bool = False,
        **kwargs
    ):
        """
        Forward pass.

        Fast path (``return_attention=False``) constructs a block-diagonal graph and
        performs one shared GNN pass. Slow path (``return_attention=True``) iterates
        per group to collect attention maps.

        :param x: Node features concatenated by group, shape [N, F_total].
        :type x: torch.Tensor
        :param edge_index: Graph connectivity [2, E].
        :type edge_index: torch.Tensor
        :param edge_weight: Optional edge weights [E].
        :type edge_weight: torch.Tensor | None
        :param mask: Unused placeholder (trainer compatibility).
        :type mask: Any | None
        :param return_attention: If True, returns per-group attention statistics.
        :type return_attention: bool
        :param return_group_outputs: If True, also return per-group node outputs.
        :type return_group_outputs: bool
        :returns:
            - y_hat: Tensor [N, out_channels] (always)
            - group_outputs (dict[str, Tensor]) if ``return_group_outputs`` is True
            - attention_per_group (dict[str, dict]) if ``return_attention`` is True
        :rtype: torch.Tensor | tuple
        """
        device = self.bias.device

        x = x.to(device)
        if edge_index is not None:
            edge_index = edge_index.to(device)
        if edge_weight is not None:
            edge_weight = edge_weight.to(device)

        N = x.size(0)
        G = self.num_groups
        batch = kwargs.get("batch")

        # Fast, stable path: no attention requested
        if not return_attention:
            h_list = []
            for gname in self.group_names:
                sl = self.group_index_map[gname]
                x_g = x[:, sl]  # [N, d_g]
                if x_g.dim() == 1:
                    x_g = x_g.unsqueeze(-1)
                h_g = self.encoders[gname](x_g)  # [N, hidden]
                h_list.append(h_g)

            H = torch.stack(h_list, dim=0)           # [G, N, hidden]
            H_flat = H.reshape(G * N, self.hidden_channels)
            edge_index_big = self._repeat_edge_index(edge_index, num_nodes=N, repeats=G, device=device)
            edge_weight_big = self._repeat_edge_weight(edge_weight, repeats=G, device=device)
            # One graph per group and per graph of the batch
            b = torch.zeros(N, dtype=torch.long, device=device) if batch is None else batch.to(device)
            batch_big = (b + torch.arange(G, device=device)[:, None] * (int(b.max()) + 1)).reshape(-1)

            y_flat = self.gnn_branch(
                H_flat,
                edge_index_big,
                edge_weight=edge_weight_big,
                batch=batch_big,
                return_attention=False,
            )  # [G*N, out_channels]

            if y_flat.dim() == 1:
                y_flat = y_flat.unsqueeze(-1)
            Y = y_flat.view(G, N, self.out_channels)

            group_outputs = {
                gname: Y[i] for i, gname in enumerate(self.group_names)
            }  # gname -> [N, out_channels]

            total = Y.sum(dim=0) / float(G)  # [N, out_channels]
            y_hat = total + self.bias        # [N, out_channels] (broadcast)

            if not return_group_outputs:
                return y_hat
            else:
                return y_hat, group_outputs

        # Slow, per-group path: needed if return_attention == True.
        total = torch.zeros(N, self.out_channels, device=device)
        group_outputs = {}
        attention_per_group = {}

        for gname, sl in self.group_index_map.items():
            x_g = x[:, sl]  # [N, d_g]
            if x_g.dim() == 1:
                x_g = x_g.unsqueeze(-1)
            h_g = self.encoders[gname](x_g)  # [N, hidden]

            y_g, attn_g = self.gnn_branch(
                h_g,
                edge_index,
                edge_weight=edge_weight,
                batch=batch,
                return_attention=True,
            )

            if y_g.dim() == 1:
                y_g = y_g.unsqueeze(-1)

            group_outputs[gname] = y_g
            attention_per_group[gname] = attn_g
            total = total + y_g

        y_hat = total / float(G) + self.bias      # average over groups, as in the fast path

        if not return_group_outputs and not return_attention:
            return y_hat
        if not return_group_outputs and return_attention:
            return y_hat, attention_per_group
        if return_attention and not return_group_outputs:
            return y_hat, attention_per_group
        if return_attention and return_group_outputs:
            return y_hat, group_outputs, attention_per_group
            
class GCNEncoder(torch.nn.Module):
    """
    Simple 2-layer Graph Convolutional Network encoder.

    This encoder maps node features into a compact latent space using
    two GCNConv layers and ReLU activation.

    Parameters
    ----------
    in_channels : int
        Number of input node features.
    out_channels : int
        Dimension of the latent embedding space.

    Examples
    --------
    >>> enc = GCNEncoder(in_channels=32, out_channels=16)
    >>> z = enc(x, edge_index)
    >>> z.shape
    torch.Size([N, 16])
    """
    def __init__(self, in_channels, out_channels):
        super(GCNEncoder, self).__init__()
        self.conv1 = GCNConv(in_channels, 2 * out_channels) 
        self.conv2 = GCNConv(2 * out_channels, out_channels) 

    def forward(self, x, edge_index):
        """
        Forward pass through the GCN encoder.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape ``[N, F]``.
        edge_index : torch.LongTensor
            Graph connectivity in COO format.

        Returns
        -------
        torch.Tensor
            Latent node representations of shape ``[N, out_channels]``.
        """
        x = self.conv1(x, edge_index).relu()
        return self.conv2(x, edge_index)

class VariationalGNNEncoder(torch.nn.Module):
    """
    Variational Graph Encoder producing mean and log-variance embeddings
    for Variational Graph Autoencoders (VGAE) or graph-based latent models.

    Supports both GCN and GraphSAGE convolutions.

    Parameters
    ----------
    in_channels : int
        Number of input node features.
    out_channels : int
        Latent embedding dimension.
    conv : {'gcn', 'sage'}, default='gcn'
        Type of graph convolution to use.

    Attributes
    ----------
    conv1 : torch_geometric.nn.MessagePassing
        First convolution layer (shared for both mu/logstd branches).
    conv_mu : torch_geometric.nn.MessagePassing
        Convolution layer producing mean embeddings.
    conv_logstd : torch_geometric.nn.MessagePassing
        Convolution layer producing log-variance embeddings.

    Examples
    --------
    >>> enc = VariationalGNNEncoder(in_channels=32, out_channels=16, conv='sage')
    >>> mu, logstd = enc(x, edge_index)
    >>> mu.shape, logstd.shape
    (torch.Size([N, 16]), torch.Size([N, 16]))
    """
    def __init__(self, in_channels, out_channels, conv='gcn'):
        super(VariationalGNNEncoder, self).__init__()
        if conv == 'gcn':
            self.conv1 = GCNConv(in_channels, 2 * out_channels)
            self.conv_mu = GCNConv(2 * out_channels, out_channels)
            self.conv_logstd = GCNConv(2 * out_channels, out_channels)
        else:
            self.conv1 = SAGEConv(in_channels, 2 * out_channels)
            self.conv_mu = SAGEConv(2 * out_channels, out_channels)
            self.conv_logstd = SAGEConv(2 * out_channels, out_channels)

    def forward(self, x, edge_index):
        """
        Compute latent mean and log-variance representations.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape ``[N, F]``.
        edge_index : torch.LongTensor
            Graph connectivity in COO format.

        Returns
        -------
        tuple of torch.Tensor
            Mean and log-variance tensors, each of shape ``[N, out_channels]``.
        """
        x = self.conv1(x, edge_index).relu()
        return self.conv_mu(x, edge_index), self.conv_logstd(x, edge_index)
