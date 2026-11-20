#!/usr/bin/env python3
"""Redraw the original saved-latent figures with isolated wander labels/output."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

BUNDLE = Path(__file__).resolve().parents[1]
PROJECT = BUNDLE.parent
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(BUNDLE / ".cache" / "matplotlib"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def single_convergence_panels(plotter, module):
    """Use the two original convergence loops; change only the panel layout."""
    np, plt = module.np, module.plt
    outputs = []
    for kind in ("distance", "similarity"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for model_name in plotter.model_names:
            latents = plotter.latents[model_name][plotter.all_correct_indices]
            n_samples = latents.shape[0]
            means = []
            for iter_idx in range(6):
                if kind == "distance":
                    values = [
                        module.euclidean(latents[i, iter_idx], latents[i, -1])
                        for i in range(n_samples)
                    ]
                else:
                    values = [
                        1 - module.cosine(latents[i, iter_idx], latents[i, -1])
                        for i in range(n_samples)
                    ]
                means.append(np.mean(values))
            ax.plot(
                range(1, 7),
                means,
                marker="o" if kind == "distance" else "s",
                linewidth=2,
                markersize=8,
                label=module.DISPLAY_NAMES.get(model_name, model_name),
                color=module.MODEL_COLORS.get(model_name, "gray"),
            )
        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel(
            (
                "Mean Distance to Final Token"
                if kind == "distance"
                else "Mean Cosine Similarity to Final Token"
            ),
            fontsize=12,
        )
        ax.set_title(
            "Distance Convergence" if kind == "distance" else "Similarity Convergence",
            fontsize=13,
            fontweight="bold",
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = plotter.output_dir / f"convergence_{kind}_panel.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        outputs.append(path)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=PROJECT / "latent_token_analys_on_gsm8k"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=BUNDLE / "figures" / "latent_analysis"
    )
    args = parser.parse_args()
    source = args.input_dir.resolve()
    output = args.output_dir.resolve()
    if not output.is_relative_to(BUNDLE):
        parser.error("--output-dir must remain inside this new figure bundle")
    if output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("Input and output directories must be separate")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = BUNDLE / "latent_manifest.json"
    original_paths = [
        PROJECT / "CODI/scripts/plot_individual_figures.py",
        PROJECT / "CODI/analyze_latent_visualization.py",
    ]
    originals = {str(p): sha256(p) for p in original_paths}
    manifest = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "status": "running",
        "exit_status": None,
        "input_dir": str(source),
        "output_dir": str(output),
        "display_names": {
            "codi": "CODI",
            "codi_sircl": "CODI+wander",
            "simcon": "SIM-CoT",
            "sircl": "SIM-CoT+wander",
        },
        "original_script_sha256": originals,
        "copied_script_sha256": {
            str(BUNDLE / "scripts" / p.name): sha256(BUNDLE / "scripts" / p.name)
            for p in original_paths
        },
        "runner_sha256": sha256(__file__),
        "algorithm": "Original IndividualPlotter methods; original float32 latent arrays and exact-float all-correct filter. Single convergence panels use the original distance/cosine loops and style in a separate 7x5 layout.",
        "master_execution": "Copied and relabeled; full UMAP/tSNE/extra analyses not run",
        "inputs": [],
        "outputs": [],
        "artist_texts": {},
    }
    for model in ("codi", "codi_sircl", "simcon", "sircl"):
        for filename in ("latents.json", "predictions.json"):
            p = source / "models" / model / "gsm8k" / "run_0" / filename
            st = p.stat()
            item = {
                "path": str(p),
                "size_bytes": st.st_size,
                "mtime_ns": st.st_mtime_ns,
            }
            if filename == "predictions.json":
                item["sha256"] = sha256(p)
            manifest["inputs"].append(item)
    stats = source / "latent_analysis/statistics.csv"
    manifest["statistics_input"] = {"path": str(stats), "sha256": sha256(stats)}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    start = time.monotonic()
    try:
        import plot_individual_figures as module
        from matplotlib.text import Text

        saved_metadata = {}
        original_savefig = module.plt.savefig

        def capture_savefig(path, *positional, **kwargs):
            fig = module.plt.gcf()
            saved_metadata[Path(path).name] = {
                "texts": sorted(
                    {x.get_text() for x in fig.findobj(Text) if x.get_text()}
                ),
                "axes_lines": [
                    [
                        {
                            "label": line.get_label(),
                            "x": [float(v) for v in line.get_xdata()],
                            "y": [float(v) for v in line.get_ydata()],
                        }
                        for line in ax.lines
                    ]
                    for ax in fig.axes
                ],
            }
            return original_savefig(path, *positional, **kwargs)

        module.plt.savefig = capture_savefig
        try:
            plotter = module.IndividualPlotter(str(source), output_dir=str(output))
            plotter.load_data(dataset="gsm8k", run=0)
            manifest["loaded_shapes"] = {
                k: list(v.shape) for k, v in plotter.latents.items()
            }
            manifest["all_correct_n"] = len(plotter.all_correct_indices)
            manifest["all_correct_indices"] = plotter.all_correct_indices.tolist()
            assert (
                manifest["all_correct_n"] == 526
            ), "Unexpected change in the original shared sample subset"
            paths = [
                plotter.plot_embedding_statistics(),
                plotter.plot_distance_to_final_all_models(),
                plotter.plot_convergence_comparisons(),
                plotter.plot_similarity_heatmaps(),
            ]
            stats_df = module.pd.read_csv(stats)
            paths.append(plotter.plot_key_statistics(stats_df))
            paths.extend(plotter.generate_all_plots())
            paths.extend(single_convergence_panels(plotter, module))
        finally:
            module.plt.savefig = original_savefig
        for kind, axis_index in (("distance", 0), ("similarity", 1)):
            original_lines = saved_metadata["03_convergence_comparison.png"][
                "axes_lines"
            ][axis_index]
            panel_lines = saved_metadata[f"convergence_{kind}_panel.png"]["axes_lines"][
                0
            ]
            assert (
                original_lines == panel_lines
            ), f"Single {kind} panel differs from original combined plot"
        manifest["single_panels_equal_combined_plot_data"] = True
        shutil.copyfile(stats, output / "statistics.csv")
        manifest["statistics_output_sha256"] = sha256(output / "statistics.csv")
        assert (
            manifest["statistics_output_sha256"]
            == manifest["statistics_input"]["sha256"]
        )
        manifest["artist_texts"] = {k: v["texts"] for k, v in saved_metadata.items()}
        assert all(
            "SIRCL" not in text
            for texts in manifest["artist_texts"].values()
            for text in texts
        )
        metadata_path = output / "plot_data.json"
        metadata_path.write_text(
            json.dumps(saved_metadata, ensure_ascii=False, indent=2) + "\n"
        )
        for p in paths:
            manifest["outputs"].append(
                {"path": str(p), "size_bytes": p.stat().st_size, "sha256": sha256(p)}
            )
        manifest["original_scripts_unchanged"] = all(
            sha256(p) == expected for p, expected in originals.items()
        )
        manifest["input_files_unchanged"] = all(
            Path(x["path"]).stat().st_size == x["size_bytes"]
            and Path(x["path"]).stat().st_mtime_ns == x["mtime_ns"]
            for x in manifest["inputs"]
        )
        assert (
            manifest["original_scripts_unchanged"] and manifest["input_files_unchanged"]
        )
        manifest["status"], manifest["exit_status"] = "complete", 0
        print(
            f"Completed: {len(paths)} figures; shared correct subset N={manifest['all_correct_n']}",
            flush=True,
        )
    except Exception:
        manifest["status"], manifest["exit_status"] = "failed", 1
        manifest["error"] = traceback.format_exc()
        raise
    finally:
        manifest["duration_seconds"] = time.monotonic() - start
        manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
