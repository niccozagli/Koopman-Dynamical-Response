import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigs

    from koopman_response.algorithms import EDMD, UlamDictionary, koopman_lifted_drift
    from koopman_response.systems import DoubleWell2D
    from koopman_response.utils.preprocessing import make_snapshots

    return (
        DoubleWell2D,
        EDMD,
        UlamDictionary,
        csr_matrix,
        eigs,
        koopman_lifted_drift,
        make_snapshots,
        np,
        plt,
    )


@app.cell
def _(np):
    dt = 1e-3
    T = 50_000.0
    sigma = 0.7
    alpha = 0.5
    x0 = np.array([-1.0, 0.0])
    seed = 0
    thin = 10
    lag_time = 0.1
    ulam_bins = [50, 50]
    ulam_bounds = [(-2.0, 2.0), (-2.0, 2.0)]
    n_generator_modes = 20
    min_reliable_count = 100
    return (
        T,
        alpha,
        dt,
        lag_time,
        min_reliable_count,
        n_generator_modes,
        seed,
        sigma,
        thin,
        ulam_bins,
        ulam_bounds,
        x0,
    )


@app.cell
def _(DoubleWell2D, T, alpha, dt, seed, sigma, thin, x0):
    system = DoubleWell2D(sigma=sigma, dt=dt, alpha=alpha)
    trajectory = system.trajectory(x0=x0, T=T, seed=seed, thin=thin)
    return system, trajectory


@app.cell
def _(T, dt, np, thin, trajectory):
    n_steps = int(np.round(T / dt))
    saved_steps = np.arange(0, n_steps + 1, thin)
    if saved_steps[-1] != n_steps:
        saved_steps = np.append(saved_steps, n_steps)
    time = saved_steps * dt
    regular_count = n_steps // thin + 1

    if time.shape[0] != trajectory.shape[0]:
        raise ValueError("time and trajectory have inconsistent lengths")
    return regular_count, time


@app.cell
def _(plt, time, trajectory):
    _trajectory_fig, _trajectory_ax = plt.subplots(figsize=(8, 3))
    _trajectory_ax.plot(time, trajectory[:, 0], lw=0.8)
    _trajectory_ax.set_xlabel(r"$t$")
    _trajectory_ax.set_ylabel(r"$x(t)$")
    _trajectory_ax.set_title("Double-Well SDE: x(t)")
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(
    EDMD,
    UlamDictionary,
    dt,
    lag_time,
    make_snapshots,
    np,
    regular_count,
    thin,
    trajectory,
    ulam_bins,
    ulam_bounds,
):
    saved_dt = dt * thin
    lag_steps = int(np.round(lag_time / saved_dt))
    if lag_steps < 1:
        raise ValueError("lag_time must be at least one saved sample interval")
    if not np.isclose(lag_steps * saved_dt, lag_time):
        raise ValueError("lag_time must be an integer multiple of dt * thin")

    trajectory_regular = trajectory[:regular_count]
    X_snap, Y_snap, dt_eff = make_snapshots(
        trajectory_regular,
        lag=lag_steps,
        dt=saved_dt,
    )

    dictionary = UlamDictionary(bins=ulam_bins, dim=2, bounds=ulam_bounds)
    edmd = EDMD(dictionary=dictionary, dt_eff=dt_eff)
    G, _A = edmd.fit_snapshots(X=X_snap, Y=Y_snap, show_progress=True)
    K = edmd.solve_koopman(use_pinv=True)
    return G, K, X_snap, Y_snap, dictionary, dt_eff


@app.cell
def _(G, X_snap, Y_snap, dictionary, dt_eff, min_reliable_count, np):
    _source_cells = dictionary.cell_indices(X_snap)
    _target_cells = dictionary.cell_indices(Y_snap)
    source_counts = np.diag(G) * X_snap.shape[0]
    interior_cell_mask = dictionary.interior_cell_mask()
    reliable_mask = (source_counts >= min_reliable_count) & interior_cell_mask
    _occupied_cells = int(np.count_nonzero(source_counts))
    _interior_cells = int(np.count_nonzero(interior_cell_mask))
    _reliable_cells = int(np.count_nonzero(reliable_mask))
    _source_out_of_bounds = float(np.mean(_source_cells < 0))
    _target_out_of_bounds = float(np.mean(_target_cells < 0))

    print(f"EDMD lag Δt = {dt_eff}")
    print(f"Snapshot pairs: {X_snap.shape[0]}")
    print(f"Occupied Ulam cells: {_occupied_cells} / {dictionary.n_features}")
    print(f"Interior Ulam cells: {_interior_cells} / {dictionary.n_features}")
    print(f"Reliable interior Ulam cells: {_reliable_cells} / {dictionary.n_features}")
    print(f"Source out-of-bounds fraction: {_source_out_of_bounds:.4f}")
    print(f"Target out-of-bounds fraction: {_target_out_of_bounds:.4f}")
    return reliable_mask, source_counts


@app.cell
def _(K, csr_matrix, dt_eff, eigs, n_generator_modes, np):
    _n_eigs = min(n_generator_modes, K.shape[0] - 2)
    if _n_eigs < 1:
        raise ValueError("Ulam partition is too small for sparse eigensolve")

    _K_sparse = csr_matrix(K)
    _eigenvalues, _right_eigvecs = eigs(
        _K_sparse,
        k=_n_eigs,
        which="LM",
        maxiter=20_000,
    )
    _order = np.argsort(-np.abs(_eigenvalues))
    discrete_eigenvalues = _eigenvalues[_order]
    right_eigvecs = _right_eigvecs[:, _order]
    generator_eigenvalues = np.log(discrete_eigenvalues) / dt_eff
    return discrete_eigenvalues, generator_eigenvalues, right_eigvecs


@app.cell
def _(generator_eigenvalues, plt):
    _ct_fig, _ct_ax = plt.subplots(figsize=(5, 4))
    _ct_ax.axvline(0.0, color="0.8", lw=1.0)
    _ct_ax.axhline(0.0, color="0.8", lw=1.0)
    _ct_ax.plot(
        generator_eigenvalues.real,
        generator_eigenvalues.imag,
        ".",
        color="red",
    )

    _ct_ax.set_xlabel(r"$\mathrm{Re}(\log(\lambda) / \Delta t)$")
    _ct_ax.set_xlim(left=-5)
    _ct_ax.set_ylabel(r"$\mathrm{Im}(\log(\lambda) / \Delta t)$")
    _ct_ax.set_title("Leading Continuous-Time EDMD Eigenvalues")
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(
    dictionary,
    discrete_eigenvalues,
    dt_eff,
    koopman_lifted_drift,
    np,
    reliable_mask,
    right_eigvecs,
    source_counts,
    system,
):
    cell_centers = dictionary.cell_centers()
    drift_estimate, _drift_generator_eigenvalues, koopman_modes = koopman_lifted_drift(
        discrete_eigenvalues=discrete_eigenvalues,
        right_eigvecs=right_eigvecs,
        observable_values=cell_centers,
        dt_eff=dt_eff,
        reliable_mask=reliable_mask,
    )
    drift_estimate_real = np.real(drift_estimate)
    true_drift = system.drift(cell_centers)
    _absolute_drift_error = np.linalg.norm(drift_estimate_real - true_drift, axis=1)
    _true_drift_norm = np.linalg.norm(true_drift, axis=1)
    _relative_error_eps = 1e-12
    relative_drift_error = _absolute_drift_error / (
        _true_drift_norm + _relative_error_eps
    )
    relative_drift_error[~reliable_mask] = np.nan
    drift_relative_rmse = float(np.sqrt(np.nanmean(relative_drift_error**2)))
    drift_imag_max = float(np.nanmax(np.abs(np.imag(drift_estimate))))

    print(
        f"Reliable interior samples per cell: "
        f"min {source_counts[reliable_mask].min():.0f}"
    )
    print(f"Relative drift RMSE on reliable cells: {drift_relative_rmse:.4g}")
    print(f"Max imaginary drift magnitude: {drift_imag_max:.4g}")
    return cell_centers, drift_estimate_real, relative_drift_error


@app.cell
def _(np, plt, reliable_mask, right_eigvecs, ulam_bins, ulam_bounds):
    _mode_index = 1
    _mode_values = np.real(right_eigvecs[:, _mode_index]).copy()
    _mode_values[~reliable_mask] = np.nan
    _mode = _mode_values.reshape(tuple(ulam_bins))
    _extent = [
        ulam_bounds[0][0],
        ulam_bounds[0][1],
        ulam_bounds[1][0],
        ulam_bounds[1][1],
    ]

    _mode_fig, _mode_ax = plt.subplots(figsize=(5, 4))
    _mode_image = _mode_ax.imshow(
        _mode.T,
        origin="lower",
        extent=_extent,
        aspect="auto",
        cmap="coolwarm",
    )
    _mode_ax.set_xlabel("x")
    _mode_ax.set_ylabel("y")
    _mode_ax.set_title(f"EDMD Eigenfunction {_mode_index} on Reliable Interior Cells")
    plt.colorbar(_mode_image, ax=_mode_ax)
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(drift_estimate_real, plt, ulam_bins, ulam_bounds):
    _drift_x = drift_estimate_real[:, 0].reshape(tuple(ulam_bins))
    _drift_y = drift_estimate_real[:, 1].reshape(tuple(ulam_bins))
    _drift_extent = [
        ulam_bounds[0][0],
        ulam_bounds[0][1],
        ulam_bounds[1][0],
        ulam_bounds[1][1],
    ]

    _drift_fig, _drift_axes = plt.subplots(
        ncols=2, figsize=(9, 4), sharex=True, sharey=True
    )
    for _drift_ax, _drift_component, _drift_title in zip(
        _drift_axes,
        [_drift_x, _drift_y],
        [r"Estimated $b_x(x,y)$", r"Estimated $b_y(x,y)$"],
    ):
        _drift_image = _drift_ax.imshow(
            _drift_component.T,
            origin="lower",
            extent=_drift_extent,
            aspect="auto",
            cmap="coolwarm",
        )
        _drift_ax.set_xlabel("x")
        _drift_ax.set_title(_drift_title)
        plt.colorbar(_drift_image, ax=_drift_ax)
    _drift_axes[0].set_ylabel("y")
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(cell_centers, drift_estimate_real, np, plt, reliable_mask):
    _quiver_stride = 2
    _quiver_mask = reliable_mask.copy()
    _quiver_mask &= np.isfinite(drift_estimate_real).all(axis=1)
    _quiver_indices = np.flatnonzero(_quiver_mask)[::_quiver_stride]

    _quiver_centers = cell_centers[_quiver_indices]
    _quiver_vectors = drift_estimate_real[_quiver_indices]
    _quiver_speed = np.linalg.norm(_quiver_vectors, axis=1)

    _quiver_fig, _quiver_ax = plt.subplots(figsize=(6, 5))
    _quiver_plot = _quiver_ax.quiver(
        _quiver_centers[:, 0],
        _quiver_centers[:, 1],
        _quiver_vectors[:, 0],
        _quiver_vectors[:, 1],
        _quiver_speed,
        angles="xy",
        scale_units="xy",
        scale=30.0,
        width=0.003,
    )
    _quiver_ax.set_xlabel("x")
    _quiver_ax.set_ylabel("y")
    _quiver_ax.set_title("Estimated 2D Drift Vector Field")
    _quiver_ax.set_aspect("equal", adjustable="box")
    plt.colorbar(_quiver_plot, ax=_quiver_ax, label=r"$\|\hat b(x,y)\|$")
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(plt, relative_drift_error, ulam_bins, ulam_bounds):
    _error_grid = relative_drift_error.reshape(tuple(ulam_bins))
    _error_extent = [
        ulam_bounds[0][0],
        ulam_bounds[0][1],
        ulam_bounds[1][0],
        ulam_bounds[1][1],
    ]

    _error_fig, _error_ax = plt.subplots(figsize=(5, 4))
    _error_image = _error_ax.imshow(
        _error_grid.T,
        origin="lower",
        extent=_error_extent,
        aspect="auto",
        cmap="magma",
    )
    _error_ax.set_xlabel("x")
    _error_ax.set_ylabel("y")
    _error_ax.set_title(r"$\|\hat b - b\| / (\|b\| + \epsilon)$")
    plt.colorbar(_error_image, ax=_error_ax, label="relative error")
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
