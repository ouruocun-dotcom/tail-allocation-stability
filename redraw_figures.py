"""Draw the spectra, pair corrections and sample covariance from the fixed-gain scan."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


INK = "#202630"
GRAY = "#747E8A"
BLUE = "#27678E"
SIZE_COLORS = {64: "#42474C", 128: "#2C609E", 256: "#00816F", 512: "#B45000", 1024: "#90448A"}
SHAPES = ("circle", "square", "diamond", "triangle", "cross")


def annotate(canvas, x, y, value, size=10, align="center"):
    canvas.setFont("Helvetica", size)
    canvas.setFillColor(HexColor(INK))
    if align == "left":
        canvas.drawString(x, y, value)
    else:
        canvas.drawCentredString(x, y, value)


class Panel:
    def __init__(self, canvas, box, x_range, y_range):
        self.canvas = canvas
        self.x, self.y, self.w, self.h = box
        self.x_range, self.y_range = x_range, y_range

    def point(self, x, y):
        xmin, xmax = self.x_range
        ymin, ymax = self.y_range
        return (self.x + self.w * (x - xmin) / (xmax - xmin),
                self.y + self.h * (y - ymin) / (ymax - ymin))

    def axes(self, x_ticks, y_ticks, x_label, y_label):
        c = self.canvas
        c.setStrokeColor(HexColor(INK))
        c.setLineWidth(0.55)
        c.rect(self.x, self.y, self.w, self.h, stroke=1, fill=0)
        for tick in x_ticks:
            x, _ = self.point(tick, 0)
            c.line(x, self.y, x, self.y - 4)
            annotate(c, x, self.y - 14, f"{tick:g}", 9)
        for tick in y_ticks:
            _, y = self.point(0, tick)
            c.line(self.x, y, self.x - 4, y)
            c.setFont("Helvetica", 9)
            c.drawRightString(self.x - 7, y - 3, f"{tick:g}")
        if x_label:
            annotate(c, self.x + self.w / 2, self.y - 29, x_label, 11)
        if y_label:
            c.saveState()
            c.translate(self.x - 40, self.y + self.h / 2)
            c.rotate(90)
            annotate(c, 0, 0, y_label, 11)
            c.restoreState()

    def reference(self, start, stop, dash=(4, 3)):
        c = self.canvas
        c.setStrokeColor(HexColor(GRAY))
        c.setLineWidth(0.7)
        c.setDash(dash)
        c.line(*self.point(*start), *self.point(*stop))
        c.setDash()

    def scatter(self, x, y, radius=1.45, color=BLUE, shape="dot"):
        for first, second in zip(x, y):
            px, py = self.point(first, second)
            marker(self.canvas, px, py, radius, color, shape)


def marker(c, x, y, radius, color, shape):
    c.setFillColor(HexColor(color))
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(0.72)
    if shape == "dot":
        c.circle(x, y, radius, stroke=0, fill=1)
    elif shape == "circle":
        c.circle(x, y, radius, stroke=1, fill=0)
    elif shape == "square":
        c.rect(x - radius, y - radius, 2 * radius, 2 * radius, stroke=1, fill=0)
    elif shape == "cross":
        c.lines([(x-radius, y-radius, x+radius, y+radius),
                 (x-radius, y+radius, x+radius, y-radius)])
    else:
        vertices = [(x, y+radius), (x-radius, y), (x, y-radius), (x+radius, y)]
        if shape == "triangle":
            vertices = [(x, y+radius), (x-radius, y-radius), (x+radius, y-radius)]
        path = c.beginPath()
        path.moveTo(*vertices[0])
        for point in vertices[1:]:
            path.lineTo(*point)
        path.close()
        c.drawPath(path, stroke=1, fill=0)


def spectra_figure(spectra, gain, destination):
    tags = ("0", "1", "2", "hard")
    clouds = [spectra[f"n1024_r0_d{tag}"] for tag in tags]
    limit = max(2, np.ceil(max(max(abs(z.real).max(), abs(z.imag).max()) for z in clouds)))
    c = Canvas(str(destination), pagesize=(545, 300), invariant=1)
    for i, (tag, z) in enumerate(zip(tags, clouds)):
        x = 51 + 124 * i
        title = f"δ = {tag}" if tag != "hard" else "Hard cutoff"
        annotate(c, x + 50, 271, title, 12)
        rightmost = z[np.argmax(z.real)]
        for y, half_width in ((154, limit), (30, 0.85)):
            central = half_width < 1
            ticks = (-.8, 0, .8) if central else (-limit, 0, limit)
            panel = Panel(c, (x, y, 100, 100), (-half_width, half_width), (-half_width, half_width))
            panel.axes(ticks, ticks if i == 0 else (), "", "Imaginary part" if i == 0 else "")
            if not central:
                panel.reference((1, -half_width), (1, half_width), (2, 2))
            c.setStrokeColor(HexColor(GRAY))
            c.ellipse(*panel.point(-gain, -gain), *panel.point(gain, gain), stroke=1, fill=0)
            visible = (abs(z.real) < half_width) & (abs(z.imag) < half_width)
            panel.scatter(z.real[visible], z.imag[visible], radius=.63 if central else .72)
            if abs(rightmost.real) < half_width and abs(rightmost.imag) < half_width:
                panel.scatter([rightmost.real], [rightmost.imag], radius=2.1, color="#AA382D")
    annotate(c, 288, 6, "Real part", 11)
    c.showPage()
    c.save()


def corrections_figure(rows, gain, destination):
    a = np.array([r["max_positive_pair"] for r in rows])
    edge = np.array([r["abscissa"] for r in rows])
    mass = np.array([r["pair_mass"] for r in rows])
    x_limit = float(np.ceil(a.max()))
    sizes = np.array([r["n"] for r in rows])
    c = Canvas(str(destination), pagesize=(558, 247), invariant=1)
    for i, (values, target, title, y_label) in enumerate((
            (a * (edge - a), 0, "(a) Eigenvalue shift", "Scaled shift"),
            (a**2 * (1 - mass), gain**2, "(b) Squared mass outside the pair", "Scaled mass"))):
        low = float(np.floor(min(values.min(), target) * 2) / 2)
        high = float(np.ceil(max(values.max(), target) * 2) / 2)
        if high == low:
            high += 0.5
        x = 57 + 271 * i
        panel = Panel(c, (x, 48, 205, 139), (0, x_limit), (low, high))
        y_ticks = np.arange(np.ceil(low * 2), np.floor(high * 2) + 1) / 2
        panel.axes((0, x_limit / 2, x_limit), y_ticks,
                   "Strongest reinforcing magnitude", y_label)
        panel.reference((0, target), (x_limit, target))
        for (n, color), shape in zip(SIZE_COLORS.items(), SHAPES):
            selected = sizes == n
            panel.scatter(a[selected], values[selected], radius=1.85, color=color, shape=shape)
        annotate(c, x + 102.5, 200, title, 11)
    annotate(c, 48, 225, "Network size", 10, align="left")
    for i, ((n, color), shape) in enumerate(zip(SIZE_COLORS.items(), SHAPES)):
        x = 138 + 78 * i
        marker(c, x, 228, 2.4, color, shape)
        annotate(c, x + 7, 225, str(n), 10, align="left")
    c.showPage()
    c.save()


def covariance_figure(rows, destination):
    c = Canvas(str(destination), pagesize=(558, 247), invariant=1)
    group = [r for r in rows if r["n"] == 512]
    entries = (
        ("0", "δ = 0", "#9E392C", "circle"),
        ("1", "δ = 1", "#8D6200", "square"),
        ("2", "δ = 2", "#22669A", "diamond"),
        ("hard", "Hard cutoff", "#227252", "cross"),
    )
    upper = np.ceil(2 * max(max(row["abscissa"], row["max_positive_pair"]) for row in group)) / 2
    y_range = (.5, upper)
    fields = ("sample_normalized_covariance", "max_positive_pair")
    for i, field in enumerate(fields):
        values = np.array([row[field] for row in group])
        if i == 0:
            bounds = (np.floor(values.min() * 10) / 10, np.ceil(values.max() * 10) / 10)
            ticks = np.linspace(*bounds, 3).round(2)
            label = "Normalized sample covariance"
        else:
            bounds = (0, upper)
            ticks = np.arange(0, upper + .1, .5)
            label = "Strongest reinforcing magnitude"
        panel = Panel(c, (61 + 270 * i, 51, 207, 146), bounds, y_range)
        panel.axes(ticks, np.arange(*y_range, .5).tolist() + [upper], label, "Spectral abscissa")
        panel.reference((bounds[0], 1), (bounds[1], 1), (3, 2))
        if i == 1:
            panel.reference((y_range[0], y_range[0]), (upper, upper), (1, 2))
            panel.reference((1, y_range[0]), (1, upper), (3, 2))
        for tag, _, color, shape in entries:
            selected = [row for row in group if row["delta"] == tag]
            panel.scatter([row[field] for row in selected],
                          [row["abscissa"] for row in selected], radius=1.8,
                          color=color, shape=shape)
    for i, (_, label, color, shape) in enumerate(entries):
        x = 107 + 101 * i
        marker(c, x, 225, 2.4, color, shape)
        annotate(c, x + 8, 222, label, 11, align="left")
    c.showPage()
    c.save()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing scan.json, spectra.npz and leading_vectors.npz")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = parser.parse_args()
    data = json.loads((args.results / "scan.json").read_text())
    assert data["complete"] and len(data["rows"]) == 576
    for filename, expected in data["hashes"].items():
        with (args.results / filename).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == expected

    rows = [r for r in data["rows"] if r["delta"] == "0"]
    spectra = np.load(args.results / "spectra.npz")
    vectors = np.load(args.results / "leading_vectors.npz")
    for row in data["rows"]:
        key = f"n{row['n']}_r{row['rep']}_d{row['delta']}"
        assert np.isclose(spectra[key].real.max(), row["abscissa"], atol=1e-12, rtol=0)
        if row["delta"] == "0":
            v = vectors[key]
            mass = np.sum(abs(v[row["selected_nodes"]])**2) / np.sum(abs(v)**2)
            assert np.isclose(mass, row["pair_mass"], atol=1e-12, rtol=0)
    args.output.mkdir(parents=True, exist_ok=True)
    spectra_figure(spectra, data["g"], args.output / "spectra_by_allocation.pdf")
    corrections_figure(rows, data["g"], args.output / "pair_corrections.pdf")
    covariance_figure(data["rows"], args.output / "sample_covariance.pdf")
    for n in sorted({r["n"] for r in rows}):
        group = [r for r in rows if r["n"] == n]
        shifts = [r["max_positive_pair"] * (r["abscissa"] - r["max_positive_pair"]) for r in group]
        exterior = [r["max_positive_pair"]**2 * (1 - r["pair_mass"]) for r in group]
        print(f"N={n}: median scaled shift {np.median(shifts):.6f}; median scaled squared mass outside the pair {np.median(exterior):.6f}")


if __name__ == "__main__":
    main()
