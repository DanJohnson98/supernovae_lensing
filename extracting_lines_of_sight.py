#author: Daniel Johnson

# Extract convergence and signed shear components along Euclid Flagship lines of sight.
# The FITS maps must contain kappa and she1/she2 (or shear1/shear2).
# Each saved result retains kappa_os/od/ds/ext and adds gamma1_os/od/ds,
# gamma2_os/od/ds, and gamma_os/od/ds_magnitude. Combined gamma1_los,
# gamma2_los, and gamma_los_magnitude use the first-order relation os + od - ds,
# not an exact nonlinear analogue of kappa_ext.
# Segment shears use the same distance interpolation/kernel as convergence, retaining
# the map's component basis; magnitudes are calculated only after interpolation.

########################################################
# Imports
########################################################
import os
import csv
import pickle
import numpy as np
import healpy as hp

from astropy.io import fits
from astropy.cosmology import WMAP7 as cosmo
from scipy.interpolate import PchipInterpolator
from scipy.integrate import quad
from multiprocessing import Pool, cpu_count


########################################################
# Settings
########################################################
iterations = 10000
project_name = "Euclid_mean"

BASE_PATH = "/160To/users/johnson/Euclid/weak_lensing/flagship_fits"
REDSHIFT_FILE = "redshifts.txt"

MAX_REDSHIFT = 8.0
RED_SHIFT_STEP = 3

NSIDE = 8192
NEST = True


########################################################
# Cosmology
########################################################
def chi(z):
    return cosmo.comoving_distance(z).value


########################################################
# Load redshift mapping
########################################################
FILE_TO_Z = {}
LOS_CACHE = []

def load_redshift_mapping():
    print("1. Loading redshift mapping")
    mapping = {}
    redshift_data = np.loadtxt(REDSHIFT_FILE, skiprows=1, ndmin=2)

    for row in redshift_data:
        step = int(row[0])
        z_med = row[4]
        if z_med <= MAX_REDSHIFT:
            mapping[step] = z_med

    print(f"Loaded {len(mapping)} shells")
    return mapping

########################################################
# LOS extraction (single-process only)
########################################################
def extract_los_fields(seed):
    rng = np.random.default_rng(seed)

    indices = np.arange(200, 0, -1)
    indices = [i for i in indices if FILE_TO_Z.get(i, np.inf) <= MAX_REDSHIFT]
    indices = indices[::RED_SHIFT_STEP]
    if len(indices) < 2:
        raise ValueError("At least two selected redshift shells are required for interpolation.")

    first_file = os.path.join(BASE_PATH, f"wl{indices[0]}.nest.fits")
    with fits.open(first_file, memmap=True) as hdul:
        n_pix = hdul[1].data.shape[0]

    pix0 = rng.integers(0, n_pix)
    theta, phi = hp.pix2ang(NSIDE, pix0, nest=NEST)

    chi_vals, kappa, shear1, shear2 = [], [], [], []

    for idx in indices:
        pix = hp.ang2pix(NSIDE, theta, phi, nest=NEST)
        z = FILE_TO_Z[idx]
        chi_vals.append(chi(z))

        filename = os.path.join(BASE_PATH, f"wl{idx}.nest.fits")
        with fits.open(filename, memmap=True) as hdul:
            data = hdul[1].data
            shear_names = []
            for aliases in (("she1", "shear1"), ("she2", "shear2")):
                name = next((name for name in aliases if name in data.names), None)
                if name is None:
                    raise KeyError(f"Missing shear column {aliases} in {filename}")
                shear_names.append(name)
            kappa.append(data["kappa"][pix])
            shear1.append(data[shear_names[0]][pix])
            shear2.append(data[shear_names[1]][pix])

    chi_vals = np.asarray(chi_vals)

    if not np.all(np.diff(chi_vals) > 0):
        raise RuntimeError("χ not increasing")

    shear1 = np.asarray(shear1)
    shear2 = np.asarray(shear2)
    if not (
        np.all(np.isfinite(shear1)) and np.all(np.isfinite(shear2))
        and not np.any(hp.mask_bad(shear1)) and not np.any(hp.mask_bad(shear2))
    ):
        raise ValueError(f"Invalid or HEALPix UNSEEN shear values for LOS seed {seed}.")

    return chi_vals, np.asarray(kappa), shear1, shear2


########################################################
# Precompute LOS cache (CRITICAL SPEEDUP)
########################################################
def precompute_los_cache():
    print("3. Precomputing LOS realizations")
    cache = []
    for i in range(iterations):
        chi_vals, k, shear1, shear2 = extract_los_fields(seed=i)

        cache.append({
            "conv": PchipInterpolator(chi_vals, chi_vals * k),
            "shear1": PchipInterpolator(chi_vals, chi_vals * shear1),
            "shear2": PchipInterpolator(chi_vals, chi_vals * shear2),
        })

    print(f"Cached {len(cache)} LOS")
    return cache


########################################################
# Fast DS integral (analytic derivatives)
########################################################
def calc_ds_fast(interp, chi_s, chi_d):
    d2 = interp.derivative(2)

    def integrand(chii):
        w = ((chi_s - chii) * (chii - chi_d)) / (chii * (chi_s - chi_d))
        return d2(chii) * w

    return quad(integrand, chi_d, chi_s, epsabs=1e-7, epsrel=1e-7)[0]


########################################################
# Worker-safe LOS evaluation
########################################################
def evaluate_los(args):
    los_idx, z_l, z_s = args

    conv = LOS_CACHE[los_idx]["conv"]

    chi_s = chi(z_s)
    chi_d = chi(z_l)

    kappa_os = conv(chi_s) / chi_s
    kappa_od = conv(chi_d) / chi_d

    kappa_ds = calc_ds_fast(conv, chi_s, chi_d)

    kappa_ext = 1 - (1-kappa_os)*(1-kappa_od)/(1-kappa_ds)

    result = {
        "kappa_os": kappa_os,
        "kappa_od": kappa_od,
        "kappa_ds": kappa_ds,
        "kappa_ext": kappa_ext
    }
    for component in (1, 2):
        shear = LOS_CACHE[los_idx][f"shear{component}"]
        result[f"gamma{component}_os"] = shear(chi_s) / chi_s
        result[f"gamma{component}_od"] = shear(chi_d) / chi_d
        result[f"gamma{component}_ds"] = calc_ds_fast(shear, chi_s, chi_d)
        result[f"gamma{component}_los"] = (
            result[f"gamma{component}_os"] + result[f"gamma{component}_od"]
            - result[f"gamma{component}_ds"]
        )

    for segment in ("os", "od", "ds", "los"):
        result[f"gamma_{segment}_magnitude"] = np.hypot(
            result[f"gamma1_{segment}"], result[f"gamma2_{segment}"]
        )

    return result


def init_los_worker(cache):
    global LOS_CACHE
    LOS_CACHE = cache


########################################################
# Lens processing
########################################################
def process_lens(name, z_l, z_s):
    print(f"Processing lens {name}")

    args = [(i, float(z_l), float(z_s)) for i in range(iterations)]

    with Pool(cpu_count(), initializer=init_los_worker, initargs=(LOS_CACHE,)) as pool:
        results = pool.map(evaluate_los, args)

    output_dir = os.path.join("Data", project_name)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, name), "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)


########################################################
# Main
########################################################

data_dict = {'Name':["Euclid"], 
             "z_l": [0.643], 
             "z_s": [1.822] }

if __name__ == "__main__":
    FILE_TO_Z = load_redshift_mapping()
    LOS_CACHE = precompute_los_cache()

    lens_list = [
        (data_dict["Name"][i], data_dict["z_l"][i], data_dict["z_s"][i])
        for i in range(len(data_dict["z_l"]))
    ]

    for lens in lens_list:
        process_lens(*lens)

    print("All lenses complete")





# def second_deriv_nonuniform(chi_arr: np.ndarray, y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
#     """Return d2y/dchi2 at interior nodes using non-uniform 3-point stencil."""
#     if len(chi_arr) < 3:
#         return np.array([]), np.array([])
#     h0 = chi_arr[1:-1] - chi_arr[:-2]
#     h1 = chi_arr[2:] - chi_arr[1:-1]
#     with np.errstate(divide="ignore", invalid="ignore"):
#         term = ((y_arr[2:] - y_arr[1:-1]) / h1) - ((y_arr[1:-1] - y_arr[:-2]) / h0)
#         d2y = 2.0 * term / (h0 + h1)
#     return chi_arr[1:-1], d2y


# def wij(chi_int: np.ndarray, chi_i: float, chi_j: float) -> np.ndarray:
#     """Lensing kernel values at interior nodes."""
#     out = np.zeros_like(chi_int)
#     if chi_i == chi_j:
#         return out
#     lo, hi = (chi_i, chi_j) if chi_i < chi_j else (chi_j, chi_i)
#     inside = (chi_int >= lo) & (chi_int <= hi)
#     out[inside] = ((chi_j - chi_int[inside]) * (chi_int[inside] - chi_i)) / (chi_j - chi_i)
#     return out


# def clip_overlap(prev_edge: float, next_edge: float, lo: float, hi: float) -> float:
#     """Length of overlap between [prev_edge, next_edge] and [lo, hi]."""
#     a = max(prev_edge, lo)
#     b = min(next_edge, hi)
#     return max(0.0, b - a)


# def kappa_ds_discrete(chi_use: np.ndarray, kappa_use: np.ndarray, chi_i: float, chi_j: float) -> float:
#     """model_generalized discrete integral with midpoint-defined cell overlaps."""
#     if len(chi_use) < 3:
#         return np.nan

#     msk = np.isfinite(chi_use) & np.isfinite(kappa_use)
#     chi_c = np.asarray(chi_use, dtype=float)[msk]
#     val_c = np.asarray(kappa_use, dtype=float)[msk]
#     if len(chi_c) < 3:
#         return np.nan

#     y = chi_c * val_c
#     chi_int, d2y = second_deriv_nonuniform(chi_c, y)
#     if chi_int.size == 0:
#         return np.nan

#     Wij = wij(chi_int, chi_i, chi_j)
#     with np.errstate(divide="ignore", invalid="ignore"):
#         integrand = (d2y / chi_int) * Wij
#         integrand[~np.isfinite(integrand)] = 0.0

#     chi_mid_left = 0.5 * (chi_c[:-2] + chi_c[1:-1])
#     chi_mid_right = 0.5 * (chi_c[1:-1] + chi_c[2:])
#     lo_ij, hi_ij = min(chi_i, chi_j), max(chi_i, chi_j)
#     overlaps = np.array(
#         [clip_overlap(chi_mid_left[k], chi_mid_right[k], lo_ij, hi_ij) for k in range(chi_int.size)]
#     )

#     contrib = integrand * overlaps
#     return float(np.nansum(contrib))



# def main() -> None:
#     args = parse_args()

#     if args.z_source <= args.z_lens:
#         raise ValueError("z-source must be greater than z-lens for kappa_ds.")
#     if args.n_samples < 1:
#         raise ValueError("n-samples must be >= 1.")
#     if args.n_cpus < 1:
#         raise ValueError("n-cpus must be >= 1.")

#     file_to_z = load_redshift_mapping(args.redshift_file)
#     sel_idx, z_use, z_all = selected_plane_indices(args.z_source, file_to_z)

#     chi_use = np.array([chi(z) for z in z_use], dtype=float)
#     chi_s = float(chi_use[-1])
#     chi_all = np.array([chi(z) for z in z_all], dtype=float)
#     chi_d = float(chi_all[int(np.argmin(np.abs(z_all - float(args.z_lens))))])

#     first_file = os.path.join(args.base_path, f"wl{int(sel_idx[0])}.nest.fits")
#     with fits.open(first_file, memmap=True) as hdul:
#         n_pix = int(hdul[1].data.shape[0])

#     rng = np.random.default_rng(args.seed)
#     pixels = rng.integers(0, n_pix, size=int(args.n_samples), endpoint=False)

#     chunk_size = max(1, int(args.chunk_size))
#     chunks: list[tuple[int, np.ndarray]] = []
#     for start in range(0, len(pixels), chunk_size):
#         chunks.append((start, pixels[start : start + chunk_size]))

#     cfg = WorkerConfig(
#         base_path=args.base_path,
#         sel_idx=sel_idx,
#         chi_use=chi_use,
#         chi_d=chi_d,
#         chi_s=chi_s,
#         quad_epsabs=float(args.quad_epsabs),
#         quad_epsrel=float(args.quad_epsrel),
#     )

#     try:
#         ctx = mp.get_context("fork")
#     except ValueError:
#         ctx = mp.get_context("spawn")

#     with ctx.Pool(processes=int(args.n_cpus), initializer=_init_worker, initargs=(cfg,)) as pool:
#         mapped = pool.map(_compute_chunk, chunks)

#     rows = [row for chunk_rows in mapped for row in chunk_rows]
#     out = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
#     out["z_lens"] = float(args.z_lens)
#     out["z_source"] = float(args.z_source)
#     out["chi_d"] = float(chi_d)
#     out["chi_s"] = float(chi_s)
#     out["frac_diff"] = (out["kappa_ds_interp"] - out["kappa_ds_discrete"]) / out["kappa_ds_interp"]

#     out.to_csv(args.output_csv, index=False)

#     n_valid = int(np.isfinite(out["frac_diff"]).sum())
#     print(f"Wrote {len(out)} rows to {args.output_csv}")
#     print(f"Valid normalized differences: {n_valid}")


# if __name__ == "__main__":
#     main()
