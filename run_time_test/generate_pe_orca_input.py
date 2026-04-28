import argparse
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Vec3:
    x: float
    y: float
    z: float

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, k: float) -> "Vec3":
        return Vec3(self.x * k, self.y * k, self.z * k)

    def __truediv__(self, k: float) -> "Vec3":
        return Vec3(self.x / k, self.y / k, self.z / k)

    def dot(self, other: "Vec3") -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: "Vec3") -> "Vec3":
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def norm(self) -> float:
        return math.sqrt(self.dot(self))

    def unit(self) -> "Vec3":
        n = self.norm()
        if n < 1e-12:
            raise ValueError("Zero-length vector")
        return self / n


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def place_atom(p1: Vec3, p2: Vec3, p3: Vec3, bond: float, angle_deg: float, dihedral_deg: float) -> Vec3:
    theta = math.radians(angle_deg)
    phi = math.radians(dihedral_deg)

    x = (p2 - p3).unit()
    v = (p1 - p2).unit()
    n = v.cross(x)
    if n.norm() < 1e-12:
        ref = Vec3(0.0, 0.0, 1.0)
        if abs(x.dot(ref)) > 0.9:
            ref = Vec3(0.0, 1.0, 0.0)
        n = ref.cross(x)
    n = n.unit()
    y = n.cross(x)

    direction = x * math.cos(theta) + y * (math.sin(theta) * math.cos(phi)) + n * (math.sin(theta) * math.sin(phi))
    return p3 + direction * bond


def build_polyethylene_backbone(repeat_units: int, cc_bond: float = 1.54, ccc_angle_deg: float = 112.0) -> list[Vec3]:
    if repeat_units < 1:
        raise ValueError("repeat_units must be >= 1")
    n_c = 2 * repeat_units

    beta = math.radians(90.0 - 0.5 * ccc_angle_deg)
    dx = cc_bond * math.cos(beta)
    dz = cc_bond * math.sin(beta)

    coords = [Vec3(0.0, 0.0, 0.0)]
    sign = 1.0
    for _ in range(1, n_c):
        coords.append(coords[-1] + Vec3(dx, 0.0, sign * dz))
        sign *= -1.0
    return coords


def pick_perpendicular_unit(v: Vec3) -> Vec3:
    basis = Vec3(1.0, 0.0, 0.0)
    if abs(v.dot(basis)) > 0.9:
        basis = Vec3(0.0, 1.0, 0.0)
    return v.cross(basis).unit()


def add_hydrogens(backbone: list[Vec3], ch_bond: float = 1.09, tetra_angle_deg: float = 109.4712206) -> list[tuple[str, Vec3]]:
    atoms: list[tuple[str, Vec3]] = []
    for c in backbone:
        atoms.append(("C", c))

    target = math.cos(math.radians(tetra_angle_deg))

    n_c = len(backbone)
    for i, c in enumerate(backbone):
        neighbors: list[Vec3] = []
        if i - 1 >= 0:
            neighbors.append(backbone[i - 1])
        if i + 1 < n_c:
            neighbors.append(backbone[i + 1])

        if len(neighbors) == 1:
            v1 = (neighbors[0] - c).unit()
            axis = (v1 * -1.0).unit()
            p = pick_perpendicular_unit(axis)
            q = axis.cross(p).unit()
            gamma = math.acos(clamp(-target, -1.0, 1.0))
            for deg in (0.0, 120.0, 240.0):
                phi = math.radians(deg)
                ring = (p * math.cos(phi) + q * math.sin(phi)).unit()
                h_dir = (axis * math.cos(gamma) + ring * math.sin(gamma)).unit()
                atoms.append(("H", c + h_dir * ch_bond))
        elif len(neighbors) == 2:
            v1 = (neighbors[0] - c).unit()
            v2 = (neighbors[1] - c).unit()
            d = (v1 + v2) * -1.0
            if d.norm() < 1e-12:
                d = pick_perpendicular_unit(v1)
            d = d.unit()

            n = v1.cross(v2)
            if n.norm() < 1e-12:
                n = pick_perpendicular_unit(d)
            n = n.unit()

            avg_dot = 0.5 * (d.dot(v1) + d.dot(v2))
            if abs(avg_dot) < 1e-12:
                cos_beta = 0.0
            else:
                cos_beta = clamp(target / avg_dot, -1.0, 1.0)
            beta = math.acos(cos_beta)

            h1 = (d * math.cos(beta) + n * math.sin(beta)).unit()
            h2 = (d * math.cos(beta) - n * math.sin(beta)).unit()
            atoms.append(("H", c + h1 * ch_bond))
            atoms.append(("H", c + h2 * ch_bond))
        else:
            raise ValueError("Unexpected neighbor count")

    return atoms


def format_orca_input(atoms: list[tuple[str, Vec3]], charge: int, multiplicity: int) -> str:
    lines: list[str] = []
    lines.append("! PBE miniprint SP def2-TZVP RIJCOSX")
    lines.append("")
    lines.append("%maxcore 1250")
    lines.append("%pal")
    lines.append("  nprocs 16")
    lines.append("end")
    lines.append("")
    lines.append(f"* xyz {charge} {multiplicity}")
    for el, v in atoms:
        lines.append(f"{el:2s} {v.x: .8f} {v.y: .8f} {v.z: .8f}")
    lines.append("*")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--repeat", type=int, required=True)
    parser.add_argument("-o", "--out", type=str, default=None)
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--mult", type=int, default=1)
    parser.add_argument("--cc", type=float, default=1.54)
    parser.add_argument("--ch", type=float, default=1.09)
    parser.add_argument("--angle", type=float, default=112.0)
    args = parser.parse_args()

    backbone = build_polyethylene_backbone(args.repeat, cc_bond=args.cc, ccc_angle_deg=args.angle)
    atoms = add_hydrogens(backbone, ch_bond=args.ch)
    text = format_orca_input(atoms, charge=args.charge, multiplicity=args.mult)

    out_path = args.out
    if out_path is None:
        out_path = f"PE_{args.repeat}.inp"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()

