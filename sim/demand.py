"""Mixed-vehicle demand. Run: python -m sim.demand"""
import os
from .build_network import ARMS, NET_DIR

# id: (vClass, length, width, max speed m/s, minGap, lateral alignment)
TYPES = {"car": ("passenger", 4.3, 1.8, 13.9, 2.0, "center"),
         "twowheeler": ("motorcycle", 2.0, 0.7, 13.9, 0.8, "compact"),
         "auto": ("passenger", 2.8, 1.4, 11.1, 1.0, "compact"),
         "bus": ("bus", 11.0, 2.5, 11.1, 2.5, "center"),
         "ambulance": ("emergency", 6.0, 2.0, 16.7, 2.5, "center")}
MIX = {"car": 0.35, "twowheeler": 0.40, "auto": 0.18, "bus": 0.07}

# total vehicles/hour entering from each approach
SCENARIOS = {
    "train":          dict(n=400, s=400, e=400, w=400),
    "peak":           dict(n=650, s=650, e=650, w=650),
    "heavy_ns":       dict(n=800, s=300, e=250, w=250),
    "two_wheeler":    dict(n=400, s=400, e=400, w=400),
}

def write_routes(scenario="train", duration=3600, path=None):
    mix = dict(MIX)
    if scenario == "two_wheeler":
        mix = {"car": 0.22, "twowheeler": 0.60, "auto": 0.13, "bus": 0.05}
    path = path or os.path.join(NET_DIR, f"{scenario}.rou.xml")
    rows = ["<routes>"]
    for vid, (cls, length, width, speed, gap, align) in TYPES.items():
        rows.append(f'<vType id="{vid}" vClass="{cls}" length="{length}" width="{width}" '
                    f'maxSpeed="{speed}" minGap="{gap}" latAlignment="{align}"/>')
    for a, rate in SCENARIOS[scenario].items():
        _, _, left, straight, right = ARMS[a]
        for turn, dest, share in [("l", left, 0.2), ("s", straight, 0.6), ("r", right, 0.2)]:
            for vid, frac in mix.items():
                p = rate * share * frac / 3600  # probability of arrival each second
                rows.append(f'<flow id="{a}_{turn}_{vid}" type="{vid}" from="{a}2C" to="C2{dest}" '
                            f'begin="0" end="{duration}" probability="{p:.5f}" '
                            f'departLane="best" departSpeed="max"/>')
    rows.append("</routes>")
    with open(path, "w") as f:
        f.write("\n".join(rows))
    return path

if __name__ == "__main__":
    for name in SCENARIOS:
        print(write_routes(name))
