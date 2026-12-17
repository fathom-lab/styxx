# -*- coding: utf-8 -*-
"""Shuffles that keep every concept inside its group (its token count, say).

A score between two models that is as high after such a shuffle cannot show that they agree on the concepts. That holds
only when the shuffle moves most of them, so groups that are too small are refused. See
papers/ai-human-alignment/en/ERRATUM_llm_breadth_2026_12_15.md for the case that made this necessary.
"""
import numpy as np


def orders_inside(groups, n, shuffles, seed):
    """`shuffles` random orders of `n` concepts, as a list of index arrays. `groups` holds one label per concept: a number,
    a text, or a row of several.

    In a group of k a concept stays where it is with chance 1/k, so on average as many concepts stay as there are
    groups. With many small groups enough of them stay to keep any score up, so there must be four concepts or more per
    group on average: then three in four or more change place."""
    labels = [g.tolist() if hasattr(g, "tolist") else g for g in groups]         # plain numbers out of numpy and torch
    labels = [tuple(g) if isinstance(g, list) else g for g in labels]
    if len(labels) != n:
        raise ValueError(f"groups ({len(labels)}) must match n_concepts ({n})")
    if n < 4:
        raise ValueError(f"groups needs at least four concepts, and there are {n}")
    if any(x is None or x != x for g in labels for x in (g if isinstance(g, tuple) else (g,))):
        raise ValueError("a label in groups is missing (None or NaN): give every concept a label")
    if shuffles < 1:
        raise ValueError("shuffles must be at least 1")
    members = {}
    for i, g in enumerate(labels):
        members.setdefault(g, []).append(i)
    if len(members) > n / 4:
        raise ValueError(f"{len(members)} groups for {n} concepts are too many: a shuffle inside them leaves too many "
                         "concepts where they are, so a score could survive it for that reason alone. Use a coarser "
                         "label, with four concepts or more per group on average")
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(shuffles):
        order = np.arange(n)
        for m in members.values():
            order[m] = rng.permutation(m)
        out.append(order)
    return out


def summary(scores, orders):
    """mean and highest score over the shuffles, and the average share of concepts that changed place"""
    still = np.arange(len(orders[0]))
    return {"mean": round(float(np.mean(scores)), 4), "max": round(float(np.max(scores)), 4),
            "moved": round(float(np.mean([np.mean(o != still) for o in orders])), 3), "shuffles": len(orders)}
