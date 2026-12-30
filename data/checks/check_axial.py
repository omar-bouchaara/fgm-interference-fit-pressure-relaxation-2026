"""Check the additional sign changes in F1/D0 hub-bore stresses (Python standard library).

Green uses the secondary J2 law at r = 50 mm. For the six constrained-interface
(CE) and two normal-Lagrange contact runs, recovered nodal stresses give a proxy
for the rate sign. No integration-point rates or contact pressures enter here.
"""
import csv
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = ("Green 80/24", "CE 80/1", "CE 129/1", "CE 129/2", "CE 129/4",
           "CE 257/1", "CE 257/4", "Contact 80/8", "Contact 80/24")
STRESSES = ("method", "time_h", "sigma_r_MPa", "sigma_theta_MPa", "sigma_z_MPa")
CROSSINGS = ("method", "saved_states", "sigma_z_0_MPa", "sigma_z_end_MPa",
             "s_z_0_MPa", "s_z_end_MPa", "s_z_left_h", "s_z_right_h",
             "s_z_left_MPa", "s_z_right_MPa", "sigma_z_left_h",
             "sigma_z_right_h", "sigma_z_left_MPa", "sigma_z_right_MPa")


def read_rows(name, header):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        try:
            rows = list(csv.reader(stream, strict=True))
        except (csv.Error, UnicodeError) as exc:
            raise ValueError(f"Invalid CSV in {name}: {exc}") from exc
        if not rows or tuple(rows[0]) != header:
            raise ValueError(f"{name} is empty or has unexpected columns")
        for line, row in enumerate(rows[1:], 2):
            if len(row) != len(header) or row[0] not in METHODS:
                raise ValueError(f"Unexpected row in {name} at record {line}")
            try:
                values = tuple(map(float, row[1:]))
            except ValueError as exc:
                raise ValueError(f"Invalid number in {name} at record {line}") from exc
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Nonfinite sample in {name}")
            yield row[0], values


def bracket(t, x, direction):
    """Find the adjacent saved outputs on opposite sides of zero."""
    if 0 in x:
        raise ValueError("Exact zero at a saved output")
    changes = [j for j in range(len(x) - 1) if (x[j] < 0) != (x[j + 1] < 0)]
    if len(changes) != 1:
        raise ValueError(f"Expected one sign change, found {len(changes)}")
    i = changes[0]
    if not direction * x[i] < 0 < direction * x[i + 1]:
        raise ValueError("Unexpected sign-change direction")
    return t[i], t[i + 1], x[i], x[i + 1]


def summarize(method, samples):
    t, radial, hoop, axial = zip(*samples)
    divisions = 8 if method == "Contact 80/8" else 24
    if (len(t) != 6 * divisions + 1 or t[0] != 0 or
            any(not math.isclose(hour, 10 ** (i / divisions), rel_tol=1e-12)
                for i, hour in enumerate(t[1:], 1))):
        raise ValueError(f"Unexpected output grid for {method}")

    deviator = []
    for r, theta, z in zip(radial, hoop, axial):
        # A common hydrostatic shift cancels in both stress differences.
        sz = (2 * z - r - theta) / 3
        eq2 = ((z - r)**2 + (z - theta)**2 + (r - theta)**2) / 2
        if eq2 <= 0 or not math.isclose(sz, z - (r + theta + z) / 3, abs_tol=1e-12):
            raise ValueError(f"Invalid stress state for {method}")
        deviator.append(sz)
    d = bracket(t, deviator, +1)
    s = bracket(t, axial, -1)
    if d[1] >= s[0]:
        raise ValueError(f"Deviator bracket must precede axial stress bracket for {method}")
    return (len(t), axial[0], axial[-1], deviator[0], deviator[-1], *d, *s)


def main():
    histories = {method: [] for method in METHODS}
    for method, row in read_rows("F1-D0-hub-bore.csv", STRESSES):
        histories[method].append(row)
    if not all(histories.values()):
        raise ValueError("F1-D0-hub-bore.csv is missing one or more histories")
    print("Additional check of saved time brackets in h at the F1/D0 hub bore (50 mm)")
    print("Method          states       s_z (- to +)          sigma_z (+ to -)")
    expected = list(read_rows("axial-crossings.csv", CROSSINGS))
    if len(expected) != len(METHODS):
        raise ValueError(f"axial-crossings.csv needs {len(METHODS)} rows")
    for method, (label, saved) in zip(METHODS, expected, strict=True):
        try:
            result = summarize(method, histories[method])
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"F1-D0-hub-bore.csv ({method}): {exc}") from exc
        if method != label or any(not math.isclose(x, y, rel_tol=1e-13, abs_tol=1e-12)
                                  for x, y in zip(result, saved, strict=True)):
            raise ValueError(f"axial-crossings.csv and F1-D0-hub-bore.csv disagree for {method}")
        print(f"{method:14} {result[0]:5}    [{result[5]:.2f}, {result[6]:.2f}]"
              f"   [{result[9]:.2f}, {result[10]:.2f}]")
    print("Green axial creep rate = 1.5e-16 * sigma_eq**3 * s_z (MPa, h).")
    print("CE and contact use recovered nodal stresses as rate-sign proxies.")
    print("All nine pairs of signed brackets agree. No interpolation was used.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"Axial check failed: {exc}") from None
