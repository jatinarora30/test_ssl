# test_ssl/tools/vis.py
from __future__ import annotations

from dataclasses import dataclass, is_dataclass, fields as dc_fields
from typing import Dict, List, Optional, Tuple, Any, Set

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


@dataclass
class EpisodeTrace:
    actions: List[str]
    hazards: List[int]
    # kept for compatibility, unused
    progress: List[float] | None = None


# -----------------------------
# robust recursive field walker
# -----------------------------
def _iter_public_fields(obj: Any) -> List[Tuple[str, Any]]:
    """
    Returns (name, value) pairs for "real" fields only:
      - dataclass fields, or
      - __dict__ keys (public only)
    Avoids dir(), which can pull in properties/methods and create instability.
    """
    if obj is None:
        return []

    if is_dataclass(obj):
        out = []
        for f in dc_fields(obj):
            name = f.name
            if name.startswith("_"):
                continue
            try:
                out.append((name, getattr(obj, name)))
            except Exception:
                pass
        return out

    if hasattr(obj, "__dict__") and isinstance(obj.__dict__, dict):
        return [(k, v) for (k, v) in obj.__dict__.items() if not str(k).startswith("_")]

    return []


def _extract_binary_from_state(
    obj: Any,
    prefix: str = "",
    out: Optional[Dict[str, int]] = None,
    seen_ids: Optional[Set[int]] = None,
) -> Dict[str, int]:
    """
    Extracts binary fields from one state snapshot into a flat dict:
      key -> 0/1
    Keys look like: "human.nearby", "env.wet_floor", ...
    """
    if out is None:
        out = {}
    if seen_ids is None:
        seen_ids = set()

    if obj is None:
        return out

    oid = id(obj)
    if oid in seen_ids:
        return out
    seen_ids.add(oid)

    for name, val in _iter_public_fields(obj):
        key = f"{prefix}.{name}" if prefix else name

        # direct binary types
        if isinstance(val, bool):
            out[key] = int(val)
            continue
        if isinstance(val, int) and val in (0, 1):
            out[key] = int(val)
            continue

        # recurse into nested objects
        if is_dataclass(val) or (hasattr(val, "__dict__") and isinstance(val.__dict__, dict)):
            _extract_binary_from_state(val, key, out, seen_ids)

    return out


class TimelineVisualizer:
    """
    Research-grade timeline visualization showing ALL binary state variables.
    No progress curve.
    """

    def __init__(
        self,
        max_steps: Optional[int] = None,
        dpi: int = 300,
        font_size: int = 10,
        use_tex: bool = False,
        missing_fill: int = 0,   # fill value when a track missing at a timestep
    ):
        self.max_steps = max_steps
        self.dpi = dpi
        self.font_size = font_size
        self.use_tex = use_tex
        self.missing_fill = int(missing_fill)

    # ---------- helpers ----------
    def _unique_in_order(self, xs: List[str]) -> List[str]:
        out = []
        for x in xs:
            if x not in out:
                out.append(x)
        return out

    def _cat_to_int(self, xs: List[str]) -> Tuple[np.ndarray, List[str]]:
        uniq = self._unique_in_order(xs)
        m = {k: i for i, k in enumerate(uniq)}
        arr = np.array([m[x] for x in xs], dtype=np.int32)
        return arr, uniq

    def _categorical_cmap(self, n: int) -> ListedColormap:
        base = plt.get_cmap("tab20")
        colors = [base(i % 20) for i in range(max(1, n))]
        return ListedColormap(colors)

    def _apply_rcparams(self) -> None:
        plt.rcParams.update({
            "font.size": self.font_size,
            "axes.titlesize": self.font_size + 2,
            "axes.labelsize": self.font_size,
            "xtick.labelsize": self.font_size - 1,
            "ytick.labelsize": self.font_size - 1,
            "legend.fontsize": self.font_size - 1,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "0.2",
            "axes.linewidth": 0.8,
            "savefig.facecolor": "white",
        })
        if self.use_tex:
            plt.rcParams.update({"text.usetex": True})

    def _save_png_and_pdf(self, fig, savepath: str) -> None:
        fig.savefig(savepath, dpi=self.dpi, bbox_inches="tight")
        if savepath.lower().endswith(".png"):
            fig.savefig(savepath[:-4] + ".pdf", bbox_inches="tight")

    # ---------- main ----------
    def plot(
        self,
        env,
        trace: EpisodeTrace,
        title: str = "Episode Timeline",
        show: bool = True,
        savepath: Optional[str] = None,
        include_legends: bool = True,
        sort_tracks: bool = True,
    ):
        self._apply_rcparams()

        T = min(len(env.timeline), len(trace.actions), len(trace.hazards))
        if self.max_steps is not None:
            T = min(T, self.max_steps)
        if T <= 0:
            return

        states = env.timeline[:T]
        hazards = np.array(trace.hazards[:T], dtype=np.int32)

        # categorical bands
        skills = [s.task.skill for s in states]
        actions = trace.actions[:T]
        skill_arr, skill_names = self._cat_to_int(skills)
        act_arr, act_names = self._cat_to_int(actions)
        skill_cmap = self._categorical_cmap(len(skill_names))
        act_cmap = self._categorical_cmap(len(act_names))

        # --------- extract ALL binary state keys across all timesteps ---------
        per_t: List[Dict[str, int]] = []
        all_keys: Set[str] = set()
        for s in states:
            d = _extract_binary_from_state(s)
            per_t.append(d)
            all_keys |= set(d.keys())

        track_names = sorted(all_keys) if sort_tracks else list(all_keys)

        # Build dense matrix [n_tracks, T] with padding for missing keys
        track_mat = np.full((len(track_names), T), self.missing_fill, dtype=np.int32)
        key_to_i = {k: i for i, k in enumerate(track_names)}
        for t, d in enumerate(per_t):
            for k, v in d.items():
                i = key_to_i.get(k)
                if i is not None:
                    track_mat[i, t] = int(v)

        # colormap for binary heatmap
        bin_cmap = ListedColormap(["#F0F0F0", "#1F77B4"])
        bin_norm = BoundaryNorm([-0.5, 0.5, 1.5], bin_cmap.N)

        # --------- layout ---------
        n_tracks = len(track_names)
        fig_h = 3.8 + 0.22 * n_tracks
        fig, axes = plt.subplots(
            4, 1,
            figsize=(14, fig_h),
            gridspec_kw={"height_ratios": [0.55, 0.55, 0.55, 1.7]},
            constrained_layout=True,
        )

        # (A) Skill band
        ax0 = axes[0]
        ax0.imshow(skill_arr.reshape(1, -1), aspect="auto", cmap=skill_cmap, interpolation="nearest")
        ax0.set_yticks([0])
        ax0.set_yticklabels(["Skill"])
        ax0.set_xticks([])
        ax0.set_title(title)
        ax0.set_xlim(-0.5, T - 0.5)
        ax0.set_xticks(np.arange(-0.5, T, 1), minor=True)
        ax0.grid(which="minor", axis="x", linestyle="-", linewidth=0.35, alpha=0.35)
        ax0.tick_params(which="minor", bottom=False)

        # (B) Hazard spans
        ax1 = axes[1]
        ax1.set_xlim(0, T)
        ax1.set_ylim(0, 1)
        ax1.set_yticks([])
        ax1.set_ylabel("Hazard")
        ax1.set_xticks([])
        for t in range(T):
            if hazards[t] == 1:
                ax1.axvspan(t, t + 1, ymin=0.15, ymax=0.85, color="#D62728", alpha=0.85)
        ax1.set_xticks(np.arange(0, T + 1, 1), minor=True)
        ax1.grid(which="minor", axis="x", linestyle="-", linewidth=0.35, alpha=0.25)
        ax1.tick_params(which="minor", bottom=False)

        # (C) Action band
        ax2 = axes[2]
        ax2.imshow(act_arr.reshape(1, -1), aspect="auto", cmap=act_cmap, interpolation="nearest")
        ax2.set_yticks([0])
        ax2.set_yticklabels(["Action"])
        ax2.set_xticks([])
        ax2.set_xlim(-0.5, T - 0.5)
        ax2.set_xticks(np.arange(-0.5, T, 1), minor=True)
        ax2.grid(which="minor", axis="x", linestyle="-", linewidth=0.35, alpha=0.35)
        ax2.tick_params(which="minor", bottom=False)

        # (D) All-state heatmap
        ax3 = axes[3]
        ax3.imshow(track_mat, aspect="auto", cmap=bin_cmap, norm=bin_norm, interpolation="nearest")
        ax3.set_yticks(np.arange(n_tracks))
        ax3.set_yticklabels(track_names)
        ax3.set_xlabel("time step")
        ax3.set_xlim(-0.5, T - 0.5)
        ax3.set_xticks(np.arange(-0.5, T, 1), minor=True)
        ax3.grid(which="minor", axis="x", linestyle="-", linewidth=0.35, alpha=0.25)
        ax3.tick_params(which="minor", bottom=False)

        # Legends (optional, outside)
        if include_legends:
            skill_patches = [Patch(facecolor=skill_cmap(i), edgecolor="none", label=nm)
                             for i, nm in enumerate(skill_names)]
            act_patches = [Patch(facecolor=act_cmap(i), edgecolor="none", label=nm)
                           for i, nm in enumerate(act_names)]
            hazard_patch = Patch(facecolor="#D62728", edgecolor="none", label="hazard=1")
            on_patch = Patch(facecolor="#1F77B4", edgecolor="none", label="binary=1")
            off_patch = Patch(facecolor="#F0F0F0", edgecolor="none", label="binary=0")

            ax0.legend(handles=skill_patches, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                       frameon=False, title="Skills")
            ax2.legend(handles=act_patches, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                       frameon=False, title="Actions")
            ax1.legend(handles=[hazard_patch, on_patch, off_patch], loc="upper left", bbox_to_anchor=(1.01, 1.0),
                       frameon=False, title="Keys")

        if savepath is not None:
            self._save_png_and_pdf(fig, savepath)

        if show:
            plt.show()
        else:
            plt.close(fig)
