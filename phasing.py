# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#     "marimo",
#     "gemmi>=0.6.6",
#     "numpy",
#     "polars",
#     "scipy",
#     "sspence @ git+https://github.com/Martynowycz-Lab/SSpence@46c6ba9",
#     "marimo-studio==0.4.2"
# ]
#
# [tool.marimo-studio]
# default = "slide"
#
# [tool.marimo-studio.cells]
# cell-2 = {ref = "cell:v1:6e94fe50fbc5d28fe2e82bf1cddbc5c368c1b97610b7edee50ddd44370425e5d:a6b0c5bfdc077b1a1903ee32ea910d85703c8b42ad737729882261d80c1b65c0:0"}
# cell-7 = {ref = "cell:v1:9357f52b328f9da088122a8a7392362b44b0247954058bc2a8e4d6fbf8270f3b:9357f52b328f9da088122a8a7392362b44b0247954058bc2a8e4d6fbf8270f3b:0"}
# ///
import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import os

    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_k, "1")

    from concurrent.futures import ThreadPoolExecutor

    import gemmi
    import marimo as mo
    import numpy as np
    import polars as pl
    from scipy.stats import gamma
    from scipy.stats import special_ortho_group
    from sspence import anneal, response
    from sspence.geometry import kernel, triple
    from sspence.symmetry import SymMap, canon_key

    return (
        SymMap, ThreadPoolExecutor, anneal, canon_key, gamma, gemmi, kernel, mo,
        np, pl, response, special_ortho_group, triple,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # A molecule from random phases

    A simulation of the experiment in Hopkins *et al.*,
    [Experimental Phasing by Dynamical Electron Diffraction](https://doi.org/10.64898/2026.12.21.775898) (2026).

    1. Take the public structure of thiostrepton (PDB 9CQ0).
    2. Simulate many-beam electron diffraction from six crystals, each swept at five beam tilts.
    3. Hide the phases. Give the lab's [Sspence](https://github.com/Martynowycz-Lab/SSpence) code only the
       intensities, the amplitudes and the geometry.
    4. Let it anneal from random phases, and compare the map with the structure.

    The measurements are simulated and the amplitudes are exact, so this is easier than the real experiment.
    """)
    return


@app.cell
def _(SymMap, ThreadPoolExecutor, canon_key, gamma, gemmi, kernel, mo, np, special_ortho_group, triple):
    WAVELENGTH = 0.0251  # Å, 200 kV
    K = 1 / WAVELENGTH
    TILTS = (-20, -10, 0, 10, 20)  # mrad
    THICKNESS = np.arange(100.0, 8001.0, 100.0)

    def load_structure():
        st = gemmi.read_structure(str(mo.notebook_dir() / "public" / "9cq0.cif"))
        st.setup_entities()
        st.remove_waters()
        return st

    def structure_factors(st, cutoff):
        """Asymmetric-unit indices and complex electron structure factors."""
        sg = gemmi.find_spacegroup_by_name(st.spacegroup_hm)
        sym = SymMap(sg.xhm())
        m = sym.map(gemmi.make_miller_array(st.cell, sg, cutoff))
        hkl = np.unique(m["asu"][~m["absent"]], axis=0)
        dc = gemmi.DensityCalculatorE()
        dc.d_min, dc.rate = 1.5, 1.5
        dc.set_grid_cell_and_spacegroup(st)
        dc.put_model_density_on_grid(st[0])
        sf = gemmi.transform_map_to_f_phi(dc.grid)
        return sg, sym, hkl, np.array([sf.get_value(*map(int, q)) for q in hkl])

    def simulate(st, cutoff, keep, crystals=6, span=45, points=5, noise=0.04, seed=1):
        """Bloch-wave intensities for every sweep, plus Sspence's three-beam terms."""
        rng = np.random.default_rng(seed)
        cell = st.cell
        sg, sym, hkl, F = structure_factors(st, cutoff)
        asu = sym.map(hkl)
        fe, true_phase = np.abs(F), np.angle(F.conj())  # Sspence uses the conjugate sign
        eq = sym.equivalents(hkl).reshape(-1, 3)
        Q = np.unique(np.vstack((eq, -eq)), axis=0)
        m = sym.map(Q)
        lookup = {int(k): i for i, k in enumerate(canon_key(hkl))}
        ind = np.array([lookup[int(v)] for v in canon_key(m["asu"])])
        sign, shift = m["sigma"], m["shift"]
        coupling = np.sqrt(1 + (0.024263102 / WAVELENGTH) ** 2) / (np.pi * cell.volume) / (2 * K)
        V = fe[ind] * coupling * np.exp(1j * (sign * true_phase[ind] + shift))

        # Dense lookups for V(h - h') and its index
        M = 2 * np.abs(Q).max(0) + 1
        table = np.zeros(2 * M + 1, complex)
        table[tuple((Q + M).T)] = V
        index = np.full(2 * M + 1, -1)
        index[tuple((Q + M).T)] = np.arange(len(Q))
        recip = np.linalg.inv(np.array(cell.orth.mat.tolist())).T

        # Find where each reflection crosses the Ewald sphere in each sweep
        omega = np.radians(np.linspace(-span, span, 1801))
        jobs = []
        for c in range(crystals):
            U = special_ortho_group.rvs(3, random_state=rng)
            thickness = rng.uniform(500, 1100)
            G = (U @ recip @ Q.T).T
            wanted = rng.random(len(Q)) < keep  # keep all five tilts of a reflection together
            for t, mrad in enumerate(TILTS):
                # Tilt toward the rotation axis (y). Tilting across it would only repeat the rotation.
                s0 = K * np.array([0, np.sin(mrad * 1e-3), np.cos(mrad * 1e-3)])
                s = excitation(G, s0, omega)
                i, j = np.nonzero(s[:, :-1] * s[:, 1:] < 0)
                slope = (s[i, j + 1] - s[i, j]) / (omega[1] - omega[0])
                at = omega[j] - s[i, j] / slope
                ok = (np.abs(slope) > 0.02) & wanted[i]
                jobs += [(c, t, G, s0, g, w, v, thickness) for g, w, v in zip(i[ok], at[ok], slope[ok])]

        steps = np.linspace(-0.002, 0.002, points)
        three_beam = triple()

        def measure(job):
            _, _, G, s0, g, w, slope, thickness = job
            s = excitation(G, s0, w + steps / slope)
            miss = np.abs(s[:, points // 2])
            near = np.flatnonzero(miss < 0.01)
            near = near[near != g]
            # Every nearby beam scatters into every other: the full Bloch-wave problem
            beams = np.r_[g, near]
            H = np.vstack([[0, 0, 0], Q[beams]])
            n = len(H)
            A = table[tuple((H[:, None] - H[None] + M).transpose(2, 0, 1))]
            A = np.repeat(A[None], points, 0)
            A[:, np.arange(n), np.arange(n)] = np.vstack([np.zeros(points), s[beams]]).T
            lam, vec = np.linalg.eigh(A)
            amp = vec[:, 1] * vec[:, 0].conj()
            wt = np.diff(gamma.cdf(np.arange(50.0, 8051.0, 100.0), a=2.0, scale=thickness / 2))
            wt /= wt.sum()
            wave = np.einsum("pi,pit->pt", amp, np.exp(2j * np.pi * lam[:, :, None] * THICKNESS))
            y = ((np.abs(wave) ** 2) @ wt).mean()
            # Phase-blind expectation: two beams
            a = fe[ind[g]] * coupling
            q2 = s[g] ** 2 + 4 * a * a
            base = ((4 * a * a / q2)[:, None] * np.sin(np.pi * np.sqrt(q2)[:, None] * THICKNESS) ** 2 @ wt).mean()
            # Detours g <- h whose two legs were both measured
            second = index[tuple((Q[g] - Q[near] + M).T)]
            h1, h2 = near[second >= 0], second[second >= 0]
            top = np.argsort(-fe[ind[h1]] * fe[ind[h2]] / (miss[h1] + 2e-4))[:34]
            h1, h2 = h1[top], h2[top]
            C = np.zeros(len(h1), complex)
            if len(h1):
                ex = np.ascontiguousarray(np.column_stack([np.zeros(points), s[g], s[h1].T]))
                args = [
                    np.ascontiguousarray(v)
                    for v in (fe[ind[h1]] * coupling, fe[ind[h2]] * coupling, ex, np.full(points, 1 / points), kernel(thickness))
                ]
                three_beam(points, 1, len(C), a, *[v.ctypes.data for v in args], C.ctypes.data)
            return y, base, C, h1, h2

        with ThreadPoolExecutor(8) as pool:
            out = list(pool.map(measure, jobs, chunksize=32))
        y, base = np.array([r[0] for r in out]), np.array([r[1] for r in out])
        g = np.array([j[4] for j in jobs])
        row = np.repeat(np.arange(len(out)), [len(r[2]) for r in out])
        C, h1, h2 = (np.concatenate([r[i] for r in out]) for i in (2, 3, 4))
        L = np.column_stack([h1, h2, g[row]])
        sigma = noise * np.maximum(y, np.median(y))
        crystal, tilt = np.array([j[0] for j in jobs]), np.array([j[1] for j in jobs])
        data = dict(
            y=y + rng.normal(size=len(y)) * sigma, sig=sigma, base=np.maximum(base, 1e-12),
            w_all=np.ones(len(y)), scale=np.ones(len(y)), d=cell.calculate_d_array(Q[g].astype("i4")),
            scan=crystal * len(TILTS) + tilt, crystal=crystal, orb=ind[g], free=rng.random(len(y)) < 0.05,
            cc2=np.bincount(row, np.abs(C) ** 2, len(y)),
            e_u=ind[L], e_s=(sign[L] * [1, 1, -1]).astype("i4"), e_row=row, C=C,
            e_const=shift[h1] + shift[h2] - shift[g[row]],
            hkl=hkl, fe=fe, centric=asu["centric"], cbase=asu["base"],
            cell=np.array(cell.parameters), space_group=sg.xhm(), names=[str(i) for i in range(crystals * len(TILTS))],
        )
        return data, dict(sg=sg, true_phase=true_phase, spot=Q[g], tilt=tilt)

    def excitation(G, s0, omega):
        c, s = np.cos(omega), np.sin(omega)
        along = s0[1] * G[:, 1, None] + s0[2] * (G[:, 2, None] * c - G[:, 0, None] * s)
        return -(2 * along + (G**2).sum(1)[:, None]) / (2 * K)

    return TILTS, load_structure, simulate


@app.cell
def _(anneal, gemmi, load_structure, np, response, simulate):
    structure = load_structure()
    CUTOFFS = {5: 0.7, 4: 0.4, 3: 0.18}  # Å: fraction of reflections simulated, to keep this quick
    ORIGINS = np.array([(0, 0, 0), (0.5, 0.5, 0), (0, 0, 0.5), (0.5, 0.5, 0.5)])  # P 43 21 2
    FRAMES = 24
    STARTS = 12

    def trajectory(data, terms, seed):
        """Replay the winning anneal and keep snapshots along the way."""
        phase = response.initial(data, seed)
        frames = [phase]
        for i, ((u, temps, _), count) in enumerate(zip(anneal.stages(data, terms), (9, 6, 8))):
            for stop in np.linspace(len(temps) / count, len(temps), count).round().astype(int):
                snapshot = anneal.solve(u, phase, temps[:stop], seed + 534297 + 9973 * i)[0]
                frames.append(snapshot)
            phase = snapshot
        return np.array(frames)

    def density(info, data, phase, size=56):
        F = (data["fe"] * np.exp(-1j * phase)).astype("c8")
        asu = gemmi.ComplexAsuData(structure.cell, info["sg"], data["hkl"].astype("i4"), F)
        return asu.transform_f_phi_to_map(exact_size=[size, size, size])

    def phase_error(data, phase, truth):
        return np.degrees((data["fe"] * np.abs(np.angle(np.exp(1j * (phase - truth))))).sum() / data["fe"].sum())

    runs = {}
    for cutoff, keep in CUTOFFS.items():
        _data, _info = simulate(structure, cutoff, keep)
        for arm in ("measured", "shuffled"):
            # Sspence's own control: move the residuals between tilts within each reflection
            _perm = None if arm == "measured" else [response.shuffle(_data, 7, 0)]
            _seen = _data if _perm is None else response.permuted(_data, _perm[0])
            _table, _terms = response.convert([_data], _perm)
            _search = anneal.search(_table, _terms, range(STARTS), 8)
            _best = int(np.argmax(_search["Q"]))  # chosen by diffraction score, never by the answer
            _path = trajectory(_table, _terms, int(_search["seeds"][_best]))
            # A crystal has several equivalent origins. Pick the one that overlays the model.
            _shifts = 2 * np.pi * _data["hkl"] @ ORIGINS.T
            _o = np.argmin([phase_error(_data, _path[-1] + _shifts[:, i], _info["true_phase"]) for i in range(4)])
            runs[cutoff, arm] = dict(
                data=_seen, info=_info, phases=_path + _shifts[:, _o], score=float(_search["Q"][_best]),
                reproduced=bool(np.allclose(_path[-1], _search["trials"][_best])),
            )
    return CUTOFFS, FRAMES, density, phase_error, runs, structure


@app.cell
def _(FRAMES, density, np, phase_error, pl, runs, structure):
    # Maps in a box around one molecule, for each resolution, arm and snapshot
    GRID = 44
    _seen = set()
    atoms = []
    for _res in structure[0][0]:
        for _at in _res:
            if _at.element.name != "H" and (_res.seqid.num, _at.name) not in _seen:
                _seen.add((_res.seqid.num, _at.name))
                atoms.append((_at.element.name, *_at.pos.tolist()))
    _xyz = np.array([a[1:] for a in atoms])
    center = (_xyz.max(0) + _xyz.min(0)) / 2
    side = float((_xyz.max(0) - _xyz.min(0)).max() + 6)
    _axis = (np.arange(GRID) + 0.5) / GRID * side - side / 2
    _pts = np.stack(np.meshgrid(_axis, _axis, _axis, indexing="ij"), -1).reshape(-1, 3) + center
    _dist = np.sqrt(((_pts[:, None] - _xyz[None]) ** 2).sum(-1)).min(1)
    _fade = np.clip((3.6 - _dist) / 0.8, 0, 1)  # show density near the molecule, not its neighbours
    _frac = _pts @ np.linalg.inv(np.array(structure.cell.orth.mat.tolist())).T

    from scipy.ndimage import map_coordinates

    _rows, _vols = [], []
    for (_cut, _arm), _r in runs.items():
        _truth = np.array(density(_r["info"], _r["data"], _r["info"]["true_phase"]))
        for _f, _p in enumerate(_r["phases"]):
            _m = np.array(density(_r["info"], _r["data"], _p))
            _v = map_coordinates(_m, (_frac * _m.shape[0]).T, order=3, mode="grid-wrap") / _m.std()
            _vols.append(np.clip((_v * _fade + 1) / 6 * 255, 0, 255).round().astype(np.uint8))
            _rows.append((_cut, _arm, _f, float(np.corrcoef(_m.ravel(), _truth.ravel())[0, 1]),
                          float(phase_error(_r["data"], _p, _r["info"]["true_phase"]))))
    assert len(_rows) == 6 * FRAMES
    frames = pl.DataFrame(_rows, orient="row", schema={
        "cutoff": pl.Int32, "arm": pl.String, "frame": pl.Int32, "cc": pl.Float32, "phase_error": pl.Float32})
    volumes = pl.DataFrame({"value": np.concatenate(_vols)})
    model = pl.DataFrame([(e, *(np.array(p) - center)) for e, *p in atoms], orient="row", schema={
        "element": pl.String, "x": pl.Float32, "y": pl.Float32, "z": pl.Float32})
    return GRID, frames, model, side, volumes


@app.cell
def _(TILTS, np, pl, runs):
    # One reflection measured at all five tilts of one crystal, as in the paper's Figure 1d
    def relative(values):
        """Percent change from the average over the five tilts. The overall scale is not measured."""
        return 100 * (values / values.mean() - 1)

    def predicted(run, phase, rows):
        """Three-beam prediction for one spot, with one scale fitted to every bright observation.

        The three-beam formula is first order: it gets the pattern right but overshoots the size.
        Sspence scores only the pattern. If the phases explain nothing, the scale falls to zero.
        """
        a = run["data"]
        term = a["C"] * np.exp(1j * ((phase[a["e_u"]] * a["e_s"]).sum(1) + a["e_const"]))
        q = np.bincount(a["e_row"], term.real, len(a["y"])) / a["base"]
        bright = a["base"] > np.median(a["base"])
        spot = np.unique(a["orb"] * 100 + a["crystal"], return_inverse=True)[1]

        def centered(v):
            n = np.bincount(spot, bright).clip(1)
            return (v - (np.bincount(spot, v * bright) / n)[spot])[bright]

        x, y = centered(q), centered(a["y"] / a["base"])
        scale = max(0.0, (x * y).sum() / (x * x).sum())
        return 100 * scale * (q[rows] - q[rows].mean())

    def choose(run):
        """The bright reflection whose intensity changes most with tilt. The fit plays no part."""
        a, info = run["data"], run["info"]
        groups = {}
        for i in range(len(a["y"])):
            groups.setdefault((a["crystal"][i], *info["spot"][i]), []).append(i)
        full = [np.array(v) for v in groups.values() if len(v) == 5 and len(set(info["tilt"][v])) == 5]
        full = [v[np.argsort(info["tilt"][v])] for v in full if a["base"][v].min() > np.median(a["base"])]
        change = {tuple(v): np.sort(np.abs(relative(a["y"][v] / a["base"][v]))) for v in full}
        # Rank by the third-largest change, so a single outlier cannot win
        return np.array(max((v for v in change if change[v][-1] < 80), key=lambda v: change[v][2]))

    _obs, _fit, spots = [], [], {}
    for (_cut, _arm), _r in runs.items():
        if _arm == "measured":
            _pick = choose(_r)
            spots[str(_cut)] = " ".join(str(int(v)) for v in _r["info"]["spot"][_pick[0]])
        _a = _r["data"]
        _ratio = _a["y"][_pick] / _a["base"][_pick]
        _err = 100 * _a["sig"][_pick] / _a["base"][_pick] / _ratio.mean()
        _obs += [(_cut, _arm, *map(float, v)) for v in zip(TILTS, relative(_ratio), _err)]
        for _f, _p in enumerate(_r["phases"]):
            _fit += [(_cut, _arm, _f, *map(float, v)) for v in zip(TILTS, predicted(_r, _p, _pick))]
    tilt_observed = pl.DataFrame(_obs, orient="row", schema={
        "cutoff": pl.Int32, "arm": pl.String, "tilt": pl.Float32, "change": pl.Float32, "error": pl.Float32})
    tilt_predicted = pl.DataFrame(_fit, orient="row", schema={
        "cutoff": pl.Int32, "arm": pl.String, "frame": pl.Int32, "tilt": pl.Float32, "change": pl.Float32})
    return spots, tilt_observed, tilt_predicted


@app.cell
def _(CUTOFFS, FRAMES, GRID, frames, pl, runs, side, spots):
    slide = {
        "cutoffs": list(CUTOFFS), "frames": FRAMES, "grid": GRID, "side": side, "spots": spots,
        "reflections": {str(c): len(runs[c, "measured"]["data"]["fe"]) for c in CUTOFFS},
        "observations": {str(c): len(runs[c, "measured"]["data"]["y"]) for c in CUTOFFS},
        "replayed": all(r["reproduced"] for r in runs.values()),
    }
    summary = frames.filter(pl.col("frame") == FRAMES - 1)
    summary
    return (slide,)


if __name__ == "__main__":
    app.run()
