"""Export a pinned EpICL neural network for ONNX inference.

The ONNX output contains learned kernel and spline channels, not a fitted
Gaussian-process substitute. MATLAB performs Student-t posterior conditioning.
"""

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import onnxruntime as ort
import torch
from epicl.regressor import _net
from torch.onnx import symbolic_helper


class NeuralHead(torch.nn.Module):
    """Expose EpICL's unmodified pretrained features and head as tensor I/O."""

    def __init__(self, network, kumo_marginals=False):
        """Register the official network and its frozen pretrained parameters."""
        super().__init__()
        self.network = network
        self.kumo_marginals = kumo_marginals

    def forward(self, x_context, y_context, x_query, latent_draw=None):
        """Return head channels at queries followed by context-input copies."""
        x = torch.cat((x_context, x_query), dim=0).unsqueeze(0)
        y = y_context.unsqueeze(0)
        # Use the functional path: the inference-only buffer path aliases slices,
        # which legacy ONNX tracing cannot represent reliably.
        g = self.network.features.__wrapped__(self.network, x, y)
        if latent_draw is not None:
            g = g + self.network.tail.zproj(latent_draw).reshape(1, 1, -1)
        head = self.network.head.__wrapped__(self.network, g, y.shape[1])[0]
        if self.kumo_marginals:
            quantiles = self.network.quantiles(g, y.shape[1]).sort(dim=-1).values
            return head, quantiles
        return head


@symbolic_helper.parse_args("v", "is", "b", "none")
def nanmean_symbolic(graph, value, dims, keepdim, dtype):
    """Lower the upstream missing-cell mean to standard ONNX operators."""
    missing = graph.op("IsNaN", value)
    zero = graph.op("Constant", value_t=torch.tensor(0.0))
    clean = graph.op("Where", missing, zero, value)
    count = graph.op("Cast", graph.op("Not", missing), to_i=1)
    axes = graph.op("Constant", value_t=torch.tensor(dims, dtype=torch.int64))
    return graph.op(
        "Div",
        graph.op("ReduceSum", clean, axes, keepdims_i=int(keepdim)),
        graph.op("ReduceSum", count, axes, keepdims_i=int(keepdim)),
    )


def matrix_transpose_symbolic(graph, value):
    """Lower PyTorch's batched matrix transpose to a rank-aware ONNX transpose."""
    rank = symbolic_helper._get_tensor_rank(value)
    if rank is None:
        raise RuntimeError("Matrix transpose requires a known tensor rank.")
    axes = list(range(rank))
    axes[-2], axes[-1] = axes[-1], axes[-2]
    return graph.op("Transpose", value, perm_i=axes)


@symbolic_helper.parse_args("v", "is", "v", "f")
def rms_norm_symbolic(graph, value, shape, weight, eps):
    """Express RMS normalization with standard reduction and arithmetic ops."""
    square = graph.op("Mul", value, value)
    axes = graph.op("Constant", value_t=torch.tensor(
        list(range(-len(shape), 0)), dtype=torch.int64))
    mean = graph.op("ReduceMean", square, axes, keepdims_i=1)
    epsilon = graph.op("Constant", value_t=torch.tensor(
        eps if eps is not None else torch.finfo(torch.float32).eps))
    normalized = graph.op("Div", value, graph.op("Sqrt", graph.op("Add", mean, epsilon)))
    return normalized if symbolic_helper._is_none(weight) else graph.op("Mul", normalized, weight)


def export(output: Path, size: str, latent: bool, kumo_marginals: bool = False):
    """Export dynamic contexts, queries and features; verify CPU numeric parity."""
    if kumo_marginals and (size != "small" or latent):
        raise ValueError("Kumo-Epi export currently supports only the non-latent small model.")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(17)
    network = _net(size, latent, None, "cpu")
    wrapper = NeuralHead(network, kumo_marginals).eval()
    inputs = (torch.randn(4, 3), torch.randn(4), torch.randn(5, 3))
    name = "kumo-epi-small" if kumo_marginals else f"epicl-{'lat-' if latent else ''}{size}"
    draws = None
    if latent:
        # Preserve upstream's fixed seeded draws for MATLAB's evidence-weighted mixture.
        draws = torch.randn(
            1, network.config["latent"]["k"], network.config["latent"]["z_dim"],
            generator=torch.Generator().manual_seed(network.config["latent"]["seed"]),
        )[0]
    export_inputs = (*inputs, draws[0]) if latent else inputs
    output_names = ["head", "kumo_quantiles"] if kumo_marginals else ["head"]
    dynamic_axes = {
        "x_context": {0: "context", 1: "features"},
        "y_context": {0: "context"},
        "x_query": {0: "queries", 1: "features"},
        "head": {0: "queries_plus_context"},
    }
    if kumo_marginals:
        dynamic_axes["kumo_quantiles"] = {0: "queries"}
    torch.onnx.register_custom_op_symbolic("aten::nanmean", nanmean_symbolic, 18)
    torch.onnx.register_custom_op_symbolic("aten::mT", matrix_transpose_symbolic, 18)
    torch.onnx.register_custom_op_symbolic("aten::rms_norm", rms_norm_symbolic, 18)
    filename = output / f"{name}.onnx"
    input_names = ["x_context", "y_context", "x_query"]
    if latent:
        input_names.append("latent_draw")
    torch.onnx.export(
        wrapper, export_inputs, str(filename), dynamo=False, opset_version=18,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    onnx.checker.check_model(str(filename))
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    session = ort.InferenceSession(str(filename), settings, providers=["CPUExecutionProvider"])
    kumo_reference = None
    if kumo_marginals:
        from huggingface_hub import hf_hub_download

        repo = "onnx-community/kumo-tabular-small-regressor-ONNX"
        revision = "71ad7c7f8aa4325b1925ea2866820c4d8b5ac235"
        reference_path = hf_hub_download(repo, "onnx/model.onnx", revision=revision)
        hf_hub_download(repo, "onnx/model.onnx_data", revision=revision)
        kumo_reference = ort.InferenceSession(
            reference_path, settings, providers=["CPUExecutionProvider"]
        )
    head_errors = []
    quantile_errors = []
    # Different sizes catch accidentally frozen context sizes and feature groups.
    for n, q, f in [(4, 5, 3), (2, 1, 1), (7, 3, 2), (5, 8, 5)]:
        xc, yc, xq = torch.randn(n, f), torch.randn(n), torch.randn(q, f)
        draw = draws[0] if latent else None
        expected_quantiles = None
        with torch.no_grad():
            g = network.features(torch.cat((xc, xq)).unsqueeze(0), yc.unsqueeze(0))
            if latent:
                g = g + network.tail.zproj(draw).reshape(1, 1, -1)
            expected = network.head(g, n)[0].numpy()
            if kumo_marginals:
                expected_quantiles = cast(torch.Tensor, network.quantiles(g, n)).sort(
                    dim=-1
                ).values.numpy()
        arrays = [xc.numpy(), yc.numpy(), xq.numpy()]
        if latent:
            arrays.append(draw.numpy())
        actual_outputs = session.run(None, dict(zip(input_names, arrays)))
        actual = np.asarray(actual_outputs[0])
        np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4)
        head_errors.append(float(np.max(np.abs(actual - expected))))
        if kumo_marginals:
            actual_quantiles = np.asarray(actual_outputs[1])
            assert expected_quantiles is not None and kumo_reference is not None
            np.testing.assert_allclose(
                actual_quantiles, expected_quantiles, atol=3e-4, rtol=3e-4
            )
            quantile_errors.append(float(np.max(np.abs(actual_quantiles - expected_quantiles))))

            # The ONNX-Community graph is Kumo's released regressor with only
            # its inputs preprocessed, so compare its marginal head directly.
            x = torch.cat((xc, xq))
            x_mu = xc.mean(0, keepdim=True)
            x_sd = xc.std(0, unbiased=False, keepdim=True) + 1e-6
            x = ((x - x_mu) / x_sd).clamp(-4, 4).numpy()
            y = ((yc - yc.mean()) / yc.std(unbiased=False).clamp_min(1e-3)).numpy()
            reference_output = kumo_reference.run(
                ["logits"],
                {
                    "x": x,
                    "y_context": y,
                    "categorical_mask": np.zeros(xc.shape[1], dtype=np.bool_),
                },
            )[0]
            reference = np.sort(np.asarray(reference_output), axis=1)
            np.testing.assert_allclose(
                actual_quantiles, reference, atol=3e-4, rtol=3e-4
            )
            quantile_errors.append(float(np.max(np.abs(actual_quantiles - reference))))
    config = dict(network.config)
    # Export the learned degrees of freedom rather than the raw tail parameter.
    config["nu"] = float(config["nu_min"] + torch.nn.functional.softplus(network.tail.gp_nu_raw))
    config.update(
        source_revision="10322713540cfd327ec73c97e2994d26bb582d6c",
        weights_revision="v1.0.0", n_estimators=1, device="cpu",
        max_head_parity_error=max(head_errors),
    )
    if kumo_marginals:
        config.update(
            marginal_model="kumo",
            max_kumo_quantile_parity_error=max(quantile_errors),
            kumo_onnx_source=(
                "onnx-community/kumo-tabular-small-regressor-ONNX"
                "@71ad7c7f8aa4325b1925ea2866820c4d8b5ac235"
            ),
        )
    if latent:
        config["latent_draws"] = draws.tolist()
    (output / f"{name}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    # Cross-language fixtures use the official posterior AND uncertainty split.
    from epicl import law
    from scipy.io import savemat
    xc, yc, xq = inputs
    with torch.no_grad():
        g = network.features(torch.cat((xc, xq)).unsqueeze(0), yc.unsqueeze(0))
        if latent:
            g = g + network.tail.zproj(draws[0]).reshape(1, 1, -1)
        head = network.head(g, len(yc))
        d = network.law(xc.numpy(), yc.numpy(), xq.numpy(), config["train_jitter"], False)
        moments = law.split(d, config["warp_bins"])
        # The optimizer normalizes labels before inference and restores units afterward.
        center = float(yc.double().mean())
        scale = max(float(yc.double().std(unbiased=False)), 1e-12)
        normalized = ((yc.double() - center) / scale).numpy()
        normalized_law = network.law(
            xc.numpy(), normalized, xq.numpy(), config["train_jitter"], False,
            kumo=kumo_marginals,
        )
        normalized_moments = law.split(normalized_law, config["warp_bins"])
    fixture = {
        "xc": xc.numpy(), "yc": yc.numpy()[:, None], "xq": xq.numpy(),
        "head": head[0].numpy(),
        "mean": moments["mean"].numpy()[:, None],
        "epistemic": np.sqrt(moments["epi2"].numpy())[:, None],
        "aleatoric": np.sqrt(moments["alea2"].numpy())[:, None],
        "predict_mean": (center + scale * normalized_moments["mean"].numpy())[:, None],
        "predict_epistemic": (scale * np.sqrt(normalized_moments["epi2"].numpy()))[:, None],
        "predict_aleatoric": (scale * np.sqrt(normalized_moments["alea2"].numpy()))[:, None],
    }
    if kumo_marginals:
        from epicl import copula

        kumo_law = copula.QuantileLaw(normalized_law["q"].sort(-1).values)
        rho = normalized_law["var_f"][0] / (
            normalized_law["var_f"][0] + normalized_law["noise"][0]
        )
        epi2, alea2 = copula.t_split(
            kumo_law, rho, float(normalized_law["nu"][0])
        )
        fixture.update(
            kumo_quantiles=kumo_law.q.numpy(),
            kumo_mean=(center + scale * kumo_law.mean().numpy())[:, None],
            kumo_epistemic=(scale * epi2.sqrt().numpy())[:, None],
            kumo_aleatoric=(scale * alea2.sqrt().numpy())[:, None],
        )
    if latent:
        fixture["latent_draw"] = draws[0].numpy()[:, None]
        fixture["weights"] = d["w"].numpy()[:, None]
        fixture["predict_weights"] = normalized_law["w"].numpy()[:, None]
    savemat(str(output / f"{name}-parity.mat"), fixture)
    if name == "epicl-small":
        savemat(str(output / "parity.mat"), fixture)
    print(json.dumps(config, indent=2))


def main():
    """Parse the destination directory and export the pretrained model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--size", choices=("small", "large"), default="small")
    parser.add_argument("--latent", action="store_true")
    parser.add_argument("--kumo-marginals", action="store_true")
    args = parser.parse_args()
    export(args.output, args.size, args.latent, args.kumo_marginals)


if __name__ == "__main__":
    main()
