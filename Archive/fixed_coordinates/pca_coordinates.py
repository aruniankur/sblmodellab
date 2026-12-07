"""Reusable PCA coordinates for a single cells-by-genes expression matrix."""
from numbers import Integral

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, svds


def normalize_counts(counts):
    counts = counts.tocsr().astype(np.float32)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    factors = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
    normalized = counts.multiply(factors[:, None]).tocsr()
    np.log1p(normalized.data, out=normalized.data)
    return normalized


def fit_sample(counts, n_genes, *, scale_genes=False):
    counts = sparse.csr_matrix(counts)
    if min(counts.shape) < 2 or counts.shape[0] < 3:
        raise ValueError("PCA needs at least three cells and two genes.")
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Expression counts must be finite and nonnegative.")
    normalized = normalize_counts(counts).astype(np.float64)
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    variance = np.maximum(
        np.asarray(normalized.power(2).mean(axis=0)).ravel() - mean**2, 0
    )
    expressed = np.flatnonzero(mean > 0)
    genes = expressed
    if n_genes is not None:
        genes = expressed[np.argsort(-variance[expressed], kind="stable")[:n_genes]]
    if n_genes is None or scale_genes:
        # Constant expressed genes stay in the input as zero columns after centering.
        scales = np.sqrt(variance[genes])
        scales[scales == 0] = 1
        matrix = normalized[:, genes].multiply(1 / scales).tocsr()
        mean = mean[genes] / scales
        total_variance = np.sum(variance[genes] / scales**2)
    else:
        matrix = normalized[:, genes]
        mean = mean[genes]
        total_variance = variance[genes].sum()

    if len(genes) < 2 or total_variance <= 0:
        raise ValueError("PCA needs at least two expressed genes with usable variation.")

    # Center implicitly so the sparse expression matrix stays sparse.
    centered = LinearOperator(
        matrix.shape,
        matvec=lambda x: matrix @ x.ravel() - mean @ x.ravel(),
        rmatvec=lambda x: matrix.T @ x.ravel() - mean * x.sum(),
        matmat=lambda x: matrix @ x - (mean @ x)[None, :],
        dtype=np.float64,
    )
    left, singular, right = svds(centered, k=2, solver="propack", maxiter=200, random_state=0)
    signs = np.sign(right[np.arange(2), np.abs(right).argmax(axis=1)])
    scores = (left * singular * signs)[:, ::-1]
    explained = singular[::-1] ** 2 / (matrix.shape[0] * total_variance)
    return scores, explained, len(genes)



def standardize_scores(scores):
    scales = scores.std(axis=0)
    tolerance = np.finfo(scores.dtype).eps * max(scores.shape) * scales.max()
    if np.any(scales <= tolerance):
        raise ValueError("Expression matrix must have two nonzero principal components.")
    return (scores - scores.mean(axis=0)) / scales


def pca_coordinates(counts, hvg=False):
    """Return standardized PC1 and PC2 scores in the input cell order.

    counts is a dense or SciPy sparse cells-by-genes matrix of raw counts.
    Each cell is normalized to 10,000 counts and log1p-transformed.
    With hvg=False, all expressed genes are used and scaled to unit variance
    where possible. An integer hvg selects up to that many expressed genes
    by normalized expression variance, with centering only before PCA.
    The returned array has shape (n_cells, 2), with mean 0 and SD 1 per column.
    """
    if hvg is not False and (isinstance(hvg, bool) or not isinstance(hvg, Integral) or hvg < 2):
        raise ValueError("hvg must be False or an integer of at least 2.")
    scores, _, _ = fit_sample(counts, None if hvg is False else hvg)
    return standardize_scores(scores)
