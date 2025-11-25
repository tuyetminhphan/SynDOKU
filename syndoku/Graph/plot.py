from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Set,
    Tuple,
)

import copy
import os
import re
import time
from collections import defaultdict, deque

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.isomorphism import DiGraphMatcher


class CRNPlot:
    """
    Plotting helper for CRN-like objects.
    """

    def __init__(self, hg: CRN):
        self.hg = hg

    def bip(
        self,
        *,
        species_prefix: str = "S:",
        reaction_prefix: str = "R:",
        figsize: Tuple[float, float] = (10, 6),
        species_color: str = "#4C72B0",
        reaction_color: str = "#DD8452",
        edge_label_fontsize: int = 9,
        node_label_fontsize: int = 10,
        title: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        save: Optional[str] = None,
        integer_ids: bool = True,
        include_stoich: bool = True,
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Bipartite CRN plot.
        """
        G = self.hg.to_networkx_bipartite(
            species_prefix=species_prefix,
            reaction_prefix=reaction_prefix,
            integer_ids=integer_ids,
            include_stoich=include_stoich,
        )

        species_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "species"]
        reaction_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "reaction"]

        pos: Dict[Any, Tuple[float, float]] = {}

        def col_pos(nodes: List[Any], x: float) -> Dict[Any, Tuple[float, float]]:
            n = len(nodes)
            if n == 0:
                return {}
            nodes_sorted = sorted(nodes, key=lambda node: str(G.nodes[node].get("label", node)))
            ys = np.linspace(0, 1, n + 2)[1:-1]
            return {node: (x, y) for node, y in zip(nodes_sorted, ys)}

        pos.update(col_pos(species_nodes, x=0.0))
        pos.update(col_pos(reaction_nodes, x=1.0))

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        # node sizes
        species_sizes = [400 + 80 * G.degree(n) for n in species_nodes]
        reaction_sizes = [500 for _ in reaction_nodes]

        # species
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=species_nodes,
            node_color=species_color,
            node_size=species_sizes,
            ax=ax,
            edgecolors="black",
            linewidths=1.0,
        )

        # reactions
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=reaction_nodes,
            node_color=reaction_color,
            node_size=reaction_sizes,
            ax=ax,
            node_shape="s",
            edgecolors="black",
            linewidths=1.0,
        )

        labels = {n: str(d.get("label", n)) for n, d in G.nodes(data=True)}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=node_label_fontsize, ax=ax)

        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=12,
            width=1.2,
        )

        edge_labels: Dict[Tuple[Any, Any], str] = {}
        if include_stoich:
            for u, v, d in G.edges(data=True):
                sto = d.get("stoich")
                if sto is None:
                    continue
                sto = int(sto)
                if sto == 1:
                    continue
                edge_labels[(u, v)] = f"×{sto}"

        if edge_labels:
            nx.draw_networkx_edge_labels(
                G,
                pos,
                edge_labels=edge_labels,
                font_size=edge_label_fontsize,
                ax=ax,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                font_weight="bold",
            )

        species_patch = mpatches.Patch(color=species_color, label="Species")
        reaction_patch = mpatches.Patch(color=reaction_color, label="Reaction / rule")
        ax.legend(
            handles=[species_patch, reaction_patch],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=2,
            frameon=False,
            fontsize=9,
        )

        ax.set_axis_off()
        if title:
            ax.set_title(title, fontsize=12)
        plt.tight_layout()
        if save:
            os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
            fig.savefig(save, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        return fig, ax

    def crn(
        self,
        *,
        species_prefix: str = "S:",
        reaction_prefix: str = "R:",
        figsize: Tuple[float, float] = (8, 6),
        species_color: str = "#4C72B0",
        reaction_color: str = "#DD8452",
        edge_label_fontsize: int = 9,
        node_label_fontsize: int = 10,
        title: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        save: Optional[str] = None,
        integer_ids: bool = True,
        include_stoich: bool = True,
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        General CRN plot (spring layout, species+reaction nodes).
        """
        G = self.hg.to_networkx_bipartite(
            species_prefix=species_prefix,
            reaction_prefix=reaction_prefix,
            integer_ids=integer_ids,
            include_stoich=include_stoich,
        )

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        pos = nx.spring_layout(G, seed=42, k=0.8)

        species_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "species"]
        reaction_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "reaction"]

        species_sizes = [350 + 70 * G.degree(n) for n in species_nodes]
        reaction_sizes = [450 for _ in reaction_nodes]

        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=species_nodes,
            node_color=species_color,
            node_size=species_sizes,
            ax=ax,
            edgecolors="black",
            linewidths=1.0,
        )

        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=reaction_nodes,
            node_color=reaction_color,
            node_size=reaction_sizes,
            ax=ax,
            node_shape="s",
            edgecolors="black",
            linewidths=1.0,
        )

        labels = {n: str(d.get("label", n)) for n, d in G.nodes(data=True)}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=node_label_fontsize, ax=ax)

        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=12,
            width=1.2,
        )

        edge_labels: Dict[Tuple[Any, Any], str] = {}
        if include_stoich:
            for u, v, d in G.edges(data=True):
                sto = d.get("stoich")
                if sto is None:
                    continue
                sto = int(sto)
                if sto == 1:
                    continue
                edge_labels[(u, v)] = f"×{sto}"

        if edge_labels:
            nx.draw_networkx_edge_labels(
                G,
                pos,
                edge_labels=edge_labels,
                font_size=edge_label_fontsize,
                ax=ax,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                font_weight="bold",
            )

        species_patch = mpatches.Patch(color=species_color, label="Species")
        reaction_patch = mpatches.Patch(color=reaction_color, label="Rule / reaction")
        ax.legend(
            handles=[species_patch, reaction_patch],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=2,
            frameon=False,
            fontsize=9,
        )

        ax.set_axis_off()
        if title:
            ax.set_title(title, fontsize=12)
        plt.tight_layout()
        if save:
            os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
            fig.savefig(save, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        return fig, ax

    def stoich(
        self,
        *,
        figsize: Tuple[float, float] = (8, 6),
        cmap: str = "RdBu_r",
        annotate: bool = True,
        fmt: str = "d",
        title: Optional[str] = None,
        show: bool = True,
        save: Optional[str] = None,
        col_label_mode: str = "rule_id",
    ) -> Tuple[pd.DataFrame, plt.Figure, plt.Axes]:
        """
        Stoichiometric matrix as heatmap.
        """
        if not isinstance(self.hg, HyperGraph):
            if not hasattr(self.hg, "incidence"):
                raise TypeError("CRNPlot.stoich currently expects HyperGraph")

        hg: HyperGraph = self.hg  # type: ignore[assignment]

        species, edges, mapping = hg.incidence()
        if not species or not edges:
            raise ValueError("HyperGraph has no species or edges")

        mat = np.zeros((len(species), len(edges)), dtype=int)
        s_idx = {s: i for i, s in enumerate(species)}
        e_idx = {e: j for j, e in enumerate(edges)}
        for (s, eid), val in mapping.items():
            mat[s_idx[s], e_idx[eid]] = val

        col_labels: List[str] = []
        for eid in edges:
            e = hg.get_edge(eid)
            if col_label_mode == "id":
                lab = eid
            elif col_label_mode == "rule":
                lab = str(e.rule)
            else:
                lab = f"{e.rule} ({eid})"
            col_labels.append(lab)

        df = pd.DataFrame(mat, index=species, columns=col_labels)

        fig, ax = plt.subplots(figsize=figsize)
        vmax = np.max(np.abs(mat)) if mat.size > 0 else 1
        vmax = max(vmax, 1)
        im = ax.imshow(df.values, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)

        ax.set_yticks(np.arange(len(species)))
        ax.set_yticklabels(df.index.tolist(), fontsize=9)
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=9)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Stoichiometric coefficient", fontsize=9)

        if annotate:
            for i in range(df.shape[0]):
                for j in range(df.shape[1]):
                    val = df.iat[i, j]
                    if val != 0:
                        ax.text(
                            j,
                            i,
                            format(val, fmt),
                            ha="center",
                            va="center",
                            color="white" if abs(val) > vmax * 0.3 else "black",
                            fontsize=8,
                        )

        if title:
            ax.set_title(title, fontsize=12)
        plt.tight_layout()
        if save:
            os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
            fig.savefig(save, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        return df, fig, ax


def plot_bip(hg: CRN, **kwargs):
    """Bipartite plot."""
    return CRNPlot(hg).bip(**kwargs)


def plot_crn(hg: CRN, **kwargs):
    """General CRN plot."""
    return CRNPlot(hg).crn(**kwargs)


def plot_stoich(hg: CRN, **kwargs):
    """Stoichiometric matrix heatmap."""
    return CRNPlot(hg).stoich(**kwargs)