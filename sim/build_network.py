"""Builds the four-way intersection (left-hand traffic). Run: python -m sim.build_network"""
import os, subprocess
import sumolib

NET_DIR = os.path.join(os.path.dirname(__file__), "net")
# approach -> (x, y, left-turn exit, straight exit, right-turn exit)
ARMS = {"n": (0, 200, "e", "s", "w"), "s": (0, -200, "w", "n", "e"),
        "e": (200, 0, "s", "w", "n"), "w": (-200, 0, "n", "e", "s")}

def build():
    os.makedirs(NET_DIR, exist_ok=True)
    path = lambda name: os.path.join(NET_DIR, name)
    nodes = ['<node id="C" x="0" y="0" type="traffic_light"/>']
    edges, cons = [], []
    for a, (x, y, left, straight, right) in ARMS.items():
        nodes.append(f'<node id="{a}" x="{x}" y="{y}"/>')
        edges.append(f'<edge id="{a}2C" from="{a}" to="C" numLanes="2" speed="13.89"/>')
        edges.append(f'<edge id="C2{a}" from="C" to="{a}" numLanes="2" speed="13.89"/>')
        # lane 0 = kerb (left) lane, lane 1 = right-turn lane
        for lane, dest, to_lane in [(0, left, 0), (0, straight, 0), (1, right, 1)]:
            cons.append(f'<connection from="{a}2C" to="C2{dest}" fromLane="{lane}" toLane="{to_lane}"/>')
    for name, tag, rows in [("x.nod.xml", "nodes", nodes), ("x.edg.xml", "edges", edges),
                            ("x.con.xml", "connections", cons)]:
        with open(path(name), "w") as f:
            f.write(f"<{tag}>\n" + "\n".join(rows) + f"\n</{tag}>\n")
    subprocess.run([sumolib.checkBinary("netconvert"), "-n", path("x.nod.xml"),
                    "-e", path("x.edg.xml"), "-x", path("x.con.xml"),
                    "--lefthand", "true", "--no-turnarounds", "true",
                    "-o", path("intersection.net.xml")], check=True)

if __name__ == "__main__":
    build()
