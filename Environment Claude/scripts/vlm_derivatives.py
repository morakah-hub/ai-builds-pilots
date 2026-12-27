"""Where the stability derivatives in ``params.py`` come from.

A small vortex-lattice model of the AWRAS planform (dimensions measured from
the Onshape CAD export): wing, elevons and the four fins. Inviscid theory
over-predicts control power at Re ~ 300k, so ``params.py`` uses these numbers
*after* the derating described there. Run it to audit or redo the estimate:

    python scripts/vlm_derivatives.py

Axes here: x forward, y left, z up, origin at the CG. Printed coefficients use
the standard aircraft sign convention (roll right +, nose up +, nose right +).
"""
from __future__ import annotations

import math

import numpy as np

S, B, C = 0.21916, 0.850, 0.27519
STATIC_MARGIN = 0.12
SWEEP = math.tan(math.radians(15.84))
# Trailing-edge break points measured on the CAD wing (y, distance aft of root LE)
TE_Y, TE_X = [0.0, 0.055, 0.146, 0.394, 0.425], [0.350, 0.350, 0.324, 0.2525, 0.245]
ELEVON_Y = (0.146, 0.394)
HINGE_X = (0.250, 0.2153)            # hinge line, aft of root LE, at the two ends
FIN_Y, FIN_LE, FIN_TE, FIN_H = 0.100, (0.226, 0.271), 0.311, 0.089


def leading_edge(y: float) -> float:
    return max(0.0, abs(y) - 0.055) * SWEEP


def trailing_edge(y: float) -> float:
    return float(np.interp(abs(y), TE_Y, TE_X))


def build_panels(x_cg: float, nx: int = 8, fins: bool = True):
    """Return bound-vortex ends A, D, control points, normals and elevon side."""
    A, D, P, N, side = [], [], [], [], []

    def add(p00, p01, p10, p11, normal, elevon):
        """p0* = front edge, p1* = rear edge, second index = spanwise end."""
        a, d = p00 + 0.25 * (p10 - p00), p01 + 0.25 * (p11 - p01)
        A.append(a); D.append(d)
        P.append(0.5 * (p00 + 0.75 * (p10 - p00) + p01 + 0.75 * (p11 - p01)))
        N.append(normal); side.append(elevon)

    half = np.concatenate([np.linspace(0, 0.055, 4)[:-1], np.linspace(0.055, 0.100, 5)[:-1],
                           np.linspace(0.100, 0.146, 5)[:-1],
                           np.linspace(0.146, 0.394, 13)[:-1], np.linspace(0.394, 0.425, 4)])
    ys = np.concatenate([-half[::-1], half[1:]])
    for y0, y1 in zip(ys[:-1], ys[1:]):
        ym = 0.5 * (y0 + y1)
        in_elevon = ELEVON_Y[0] < abs(ym) < ELEVON_Y[1]
        n_flap = nx // 4
        for i in range(nx):
            def x_at(y: float, k: int) -> float:
                le, te = leading_edge(y), trailing_edge(y)
                hinge = float(np.interp(abs(y), ELEVON_Y, HINGE_X)) if in_elevon else le + 0.75 * (te - le)
                m = nx - n_flap
                return le + (hinge - le) * k / m if k <= m else hinge + (te - hinge) * (k - m) / n_flap
            corner = lambda y, k: np.array([x_cg - x_at(y, k), y, 0.0])
            elevon = int(np.sign(ym)) if in_elevon and i >= nx - n_flap else 0
            add(corner(y0, i), corner(y1, i), corner(y0, i + 1), corner(y1, i + 1), np.array([0., 0., 1.]), elevon)
    if fins:
        zs = np.linspace(0.0, FIN_H, 6)
        for yf in (FIN_Y, -FIN_Y):
            for sgn in (1, -1):
                for z0, z1 in zip(zs[:-1], zs[1:]):
                    for i in range(4):
                        def corner(z: float, k: int):
                            le = FIN_LE[0] + (FIN_LE[1] - FIN_LE[0]) * z / FIN_H
                            return np.array([x_cg - (le + (FIN_TE - le) * k / 4), yf, sgn * max(z, 1e-4)])
                        add(corner(z0, i), corner(z1, i), corner(z0, i + 1), corner(z1, i + 1), np.array([0., 1., 0.]), 0)
    return tuple(np.array(v) for v in (A, D, P, N, side))


def influence(P: np.ndarray, A: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Velocity at P from unit horseshoe vortices (trailing legs run aft, -x)."""
    r1, r2 = P[:, None] - A[None], P[:, None] - D[None]
    n1, n2 = np.linalg.norm(r1, axis=2), np.linalg.norm(r2, axis=2)
    core = 1e-8
    bound = np.cross(r1, r2) * ((n1 + n2) / (n1 * n2 * (n1 * n2 + (r1 * r2).sum(2)) + core))[..., None]
    aft = np.array([-1.0, 0.0, 0.0])
    leg = lambda r, n: np.cross(np.broadcast_to(aft, r.shape), r) / (n * (n - r @ aft) + core)[..., None]
    return (bound - leg(r1, n1) + leg(r2, n2)) / (4 * math.pi)


def solve(geom, alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0, de=0.0, da=0.0) -> dict[str, float]:
    """Force/moment coefficients. p, q, r are the usual non-dimensional rates."""
    A, D, P, N, side = geom
    # Standard-sense rates -> x-forward/y-left/z-up vector, at unit airspeed
    omega = np.array([2 * p / B, -2 * q / C, -2 * r / B])
    # Air velocity relative to the aircraft; beta > 0 = wind from the right
    wind = -np.array([math.cos(alpha) * math.cos(beta), -math.sin(beta), -math.sin(alpha) * math.cos(beta)])
    deflect = np.where(side > 0, de + da, np.where(side < 0, de - da, 0.0))   # trailing edge down +
    n = N.copy()
    n[:, 0] -= np.sin(deflect)          # trailing edge down tilts the normal aft
    local = wind - np.cross(np.broadcast_to(omega, P.shape), P)
    gamma = np.linalg.solve(np.einsum("ijk,ik->ij", influence(P, A, D), n), -(local * n).sum(1))
    mid = 0.5 * (A + D)
    v = wind - np.cross(np.broadcast_to(omega, mid.shape), mid) + np.einsum("ijk,j->ik", influence(mid, A, D), gamma)
    F = 2 * gamma[:, None] * np.cross(v, D - A)          # unit speed, density 1 -> divide by q S = S/2
    M = np.cross(mid, F)
    f, m = F.sum(0) / S, M.sum(0) / S
    return dict(CL=f[2] * math.cos(alpha) - f[0] * math.sin(alpha), CY=-f[1],
                Cl=m[0] / B, Cm=-m[1] / C, Cn=-m[2] / B)


def main() -> None:
    h = 0.01
    d = lambda g, key, var, **base: (solve(g, **{**base, var: h})[key] - solve(g, **{**base, var: -h})[key]) / (2 * h)
    wing = build_panels(0.0, fins=False)
    x_np = -(d(wing, "Cm", "alpha") / d(wing, "CL", "alpha")) * C
    x_cg = x_np - STATIC_MARGIN * C
    print(f"wing alone CL_alpha {d(wing, 'CL', 'alpha'):.3f} (Helmbold: {2*math.pi*3.3/(2+math.sqrt(3.3**2+4)):.3f})")
    print(f"neutral point {x_np*1000:.1f} mm, CG at {STATIC_MARGIN:.0%} static margin {x_cg*1000:.1f} mm aft of wing root LE")
    g = build_panels(x_cg)
    print(f"CL_alpha {d(g,'CL','alpha'):+.3f}   Cm_alpha {d(g,'Cm','alpha'):+.3f}   Cm_q {d(g,'Cm','q'):+.3f}   CL_q {d(g,'CL','q'):+.3f}")
    print(f"CL_de    {d(g,'CL','de'):+.3f}   Cm_de    {d(g,'Cm','de'):+.3f}   Cl_da {d(g,'Cl','da'):+.3f}   Cl_p {d(g,'Cl','p'):+.3f}")
    print(f"Cn_beta  {d(g,'Cn','beta'):+.4f}  CY_beta {d(g,'CY','beta'):+.3f}   Cn_r {d(g,'Cn','r'):+.4f}  CY_r {d(g,'CY','r'):+.3f}")
    a = math.radians(6.0)
    CL = solve(g, alpha=a)["CL"]
    print(f"per unit CL (at CL={CL:.2f}): Cl_beta {d(g,'Cl','beta',alpha=a)/CL:+.3f}   Cl_r {d(g,'Cl','r',alpha=a)/CL:+.3f}"
          f"   Cn_p {d(g,'Cn','p',alpha=a)/CL:+.3f}   Cn_da {d(g,'Cn','da',alpha=a)/CL:+.3f}")
    print(f"at zero lift: Cl_beta {d(g,'Cl','beta'):+.4f}   Cn_p {d(g,'Cn','p'):+.4f}   Cn_da {d(g,'Cn','da'):+.4f}")


if __name__ == "__main__":
    main()
