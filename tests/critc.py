"""
N point lenses: image positions, time-delay surface, critical curves and caustics.

    python n_point_lenses.py            # N = 5
    python n_point_lenses.py 20         # N = 20
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from gwlens.solver import solver2d, geometric

# ---- settings
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5    # number of point lenses
y = (0., 0.)                                       # source position
seed = 1

# ---- lens: N point masses, total mass 1, random positions in a disc of radius 1
rng = np.random.default_rng(seed)
masses = np.full(N, 1.0 / N)
r, phi = np.sqrt(rng.uniform(0, 1, N)), rng.uniform(0, 2 * np.pi, N)
centers = np.c_[r * np.cos(phi), r * np.sin(phi)]

lens = solver2d.point_mass(masses[0], centers[0])
for m, c in zip(masses[1:], centers[1:]):
    lens = lens + solver2d.point_mass(m, c)

# ---- images: positions, time delays, magnifications, types (earliest first)
im = geometric.images(lens, y)
t_delay = im["T"] - im["T"][0]
print(f"{len(im['T'])} images for y = {y}")
for x, td, mu, typ in zip(im["x"], t_delay, im["mu"], im["type"]):
    print(f"  x = ({x[0]:+.4f}, {x[1]:+.4f})   time delay = {td:.4f}   mu = {mu:+.4f}   {typ}")
n_min, n_sad = np.sum(im["n"] == 0), np.sum(im["n"] == 0.5)
print(f"check: saddles - minima = {n_sad - n_min} (must be N - 1 = {N - 1})")

# ---- critical curves and caustics
curves = geometric.critical_curves(lens, extent=2.5, center=(0, 0))

# ---- time-delay surface T(x) - T(first image) on a grid
L = 2
g = np.linspace(-L, L, 600)
X1, X2 = np.meshgrid(g, g)
T = 0.5 * ((X1 - y[0]) ** 2 + (X2 - y[1]) ** 2) - lens.psi(X1, X2) - im["T"][0]

# ---- plot
fig, ax = plt.subplots(figsize=(6.5, 6))
levels = np.linspace(0, np.percentile(T, 60), 40)
cs = ax.contourf(X1, X2, T, levels=levels, cmap="viridis", extend="max")
ax.contour(X1, X2, T, levels=levels, colors="k", linewidths=0.3, alpha=0.4)
fig.colorbar(cs, ax=ax, label="time delay  T(x) − T(first image)")

for i, cc in enumerate(curves):
    ax.plot(*cc["critical"].T, color="white", lw=1.5, label="critical curves" if i == 0 else None)
    ax.plot(*cc["caustic"].T, color="red", lw=1.2, ls="--", label="caustics" if i == 0 else None)

ax.plot(*centers.T, "k+", ms=8, mew=1.5, label="point lenses")
ax.plot(*y, "*", color="red", ms=14, mec="k", label="source")
marker = {0.0: "o", 0.5: "s", 1.0: "^"}
for x, n, typ in zip(im["x"], im["n"], im["type"]):
    ax.plot(*x, marker[float(n)], color="orange", mec="k", ms=8)
for n, typ in ((0.0, "minimum image"), (0.5, "saddle image"), (1.0, "maximum image")):
    if np.any(im["n"] == n):
        ax.plot([], [], marker[n], color="orange", mec="k", ms=8, label=typ)

ax.set(xlim=(-L, L), ylim=(-L, L), aspect="equal", xlabel="$x_1$", ylabel="$x_2$",
       title=f"{N} point lenses, {len(im['T'])} images")
ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
fig.tight_layout()
fig.savefig(f"n_point_lenses_N{N}.png", dpi=150)
plt.show()