"""Draw the reuse protocol and an observed CAMELS audit at manuscript width."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from lxml import etree


WIDTH = 520
FONT = "Times New Roman"
INK, MUTED, LINE = "#203749", "#4C606D", "#B2C1C9"
BLUE, PALE_BLUE = "#315F82", "#E8F1F8"
TEAL, PALE_TEAL = "#256754", "#E4F1E9"
OCHRE, PALE_OCHRE = "#874D29", "#FAEFDE"
VIOLET, PALE_VIOLET = "#594C73", "#F0ECF6"
PAPER, SLATE = "#FBFCFD", "#526776"
EXAMPLE = "5a915e794069586caf2c489539e9a7f7"
GRID_LOG = "runs/active/fgcs-submission-core-20261024/main-static.jsonl"
PAIR_LOG = "runs/active/contract-boundary-20261114/matched-paths-v2/audits.jsonl"
ROLE_NAMES = {"a00": "Run record", "a01": "Configurations", "a02": "Input record",
              "a03": "Artifact", "a04": "Gauge ID", "a07": "Receipt"}


class Drawing:
    """Use one drawing unit per printed point, with the origin at the top left."""

    def __init__(self, height):
        self.height = height
        self.fig = plt.figure(figsize=(WIDTH / 72, height / 72), facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.axis("off")
        self.parts = {}
        self.group("canvas")

    def group(self, name):
        self.current = name
        self.parts[name] = []

    def mark(self, artist):
        ids = self.parts[self.current]
        gid = f"{self.current}-{len(ids)+1}"
        artist.set_gid(gid)
        artist.set_zorder(2)
        ids.append(gid)
        return artist

    def text(self, x, y, value, size=9.5, color=INK, align="left", bold=False, italic=False):
        return self.mark(self.ax.text(x, y, value, fontsize=size, fontfamily=FONT,
                         fontweight="bold" if bold else "normal",
                         fontstyle="italic" if italic else "normal", color=color,
                         ha=align, va="center", linespacing=1.05))

    def line(self, points, color=LINE, width=0.8, dash=None):
        x, y = zip(*points)
        return self.mark(self.ax.plot(x, y, color=color, linewidth=width,
                            linestyle=dash or "-", solid_capstyle="round",
                            solid_joinstyle="round")[0])

    def arrow(self, points, color=SLATE, width=1.05):
        x, y = points[-1]
        px, py = points[-2]
        length = math.hypot(x - px, y - py)
        ux, uy = (x - px) / length, (y - py) / length
        base = (x - 4.2 * ux, y - 4.2 * uy)
        self.line([*points[:-1], base], color, width)
        self.poly([(x,y),(base[0] - 2.05*uy,base[1] + 2.05*ux),
                          (base[0] + 2.05*uy,base[1] - 2.05*ux)], color)

    def box(self, x, y, w, h, fill="white", stroke=LINE, radius=2.3, width=0.8):
        return self.mark(self.ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle=f"round,pad=0,rounding_size={radius}",facecolor=fill,
            edgecolor=stroke,linewidth=width)))

    def poly(self, points, fill, stroke="none", width=0.8):
        return self.mark(self.ax.add_patch(Polygon(points,closed=True,facecolor=fill,
                         edgecolor=stroke,linewidth=width,joinstyle="round")))

    def document(self, x, y, w, h, fill=PAPER, stroke=SLATE, fold=7):
        self.poly([(x,y),(x+w-fold,y),(x+w,y+fold),(x+w,y+h),(x,y+h)],
                  fill,stroke)
        self.line([(x+w-fold,y),(x+w-fold,y+fold),(x+w,y+fold)],stroke,0.65)

    def circle(self, x, y, radius, fill, stroke="none", width=0.7):
        return self.mark(self.ax.add_patch(Circle((x, y), radius, facecolor=fill,
                                                  edgecolor=stroke, linewidth=width)))

    def panel(self, x, y, w, h, title, body, header, border):
        self.box(x, y, w, h, fill=body, stroke=border, radius=2.3, width=0.65)
        self.box(x+0.35, y+0.35, w-0.7, 18.5, fill=header, stroke="none", radius=2)
        self.line([(x+0.5, y+19), (x+w-0.5, y+19)], border, 0.6)
        self.text(x+w/2, y+9.8, title, 11.6, INK, "center", bold=True)

    def file_icon(self, x, y, color, fill="white"):
        self.document(x, y, 13, 16, fill, color, fold=3.8)
        self.line([(x+3, y+7.5), (x+9.5, y+7.5)], color, 0.8)
        self.line([(x+3, y+11), (x+8, y+11)], color, 0.8)

    def write(self, directory, name, title, alt, provenance):
        self.fig.savefig(directory/f"{name}.pdf",metadata={"Title":title,"Creator":"Matplotlib"})
        self.fig.savefig(directory/f"{name}.png",dpi=300)
        svg = directory/f"{name}.svg"
        self.fig.savefig(svg,metadata={"Title":title,"Description":alt})
        # Keep type live and related marks together when the SVG is opened in an editor.
        doc = etree.parse(str(svg))
        svg_ns = "{http://www.w3.org/2000/svg}"
        artists = {el.get("id"):el for el in doc.iter() if el.get("id")}
        for name_group, ids in self.parts.items():
            if not ids:
                continue
            first = artists[ids[0]]
            parent = first.getparent()
            group = etree.Element(svg_ns+"g",id=name_group)
            parent.insert(parent.index(first),group)
            for gid in ids:
                group.append(artists[gid])
        doc.write(str(svg),encoding="utf-8",xml_declaration=True)
        (directory/f"{name}.alt.txt").write_text(alt+"\n",encoding="utf-8")
        (directory/f"{name}.provenance.json").write_text(json.dumps(provenance,indent=2)+"\n",
                                                         encoding="utf-8")
        plt.close(self.fig)


def protocol(out):
    g = Drawing(194)
    g.group("architecture-panels")
    g.panel(2, 2, 99, 189, "Inputs", "#FAFBFD", "#E7EDF4", "#B3BECA")
    g.panel(108, 2, 137, 189, "Model and evidence", "#F8FBF9", "#E4EEE9", "#A6BFB3")
    g.panel(260, 2, 258, 189, "Audit or execution", "#FBFAFD", "#EBE8F2", "#BAB4C9")

    g.group("request")
    g.box(8, 31, 87, 30, PALE_BLUE, "#849FB2")
    g.file_icon(13, 38, BLUE)
    g.text(32, 40.2, r"Request $q$", 10.45, BLUE, bold=True)
    g.text(32, 52.0, r"Contract $F_q$", 9.15)

    g.group("planning-inputs")
    g.box(8, 83, 87, 32, PALE_OCHRE, "#C1A587")
    for y, knob in [(94, 19), (103, 23)]:
        g.line([(13, y), (27, y)], OCHRE, 0.95)
        g.circle(knob, y, 1.9, "white", OCHRE)
    g.text(32, 93.2, "Model prior", 10.2, OCHRE, bold=True)
    g.text(32, 105.4, "Frozen costs", 9.2)

    g.group("candidate")
    g.box(8, 149, 87, 33, "#E9F2EE", "#8DAA9B")
    g.document(16.5, 156.5, 12, 14, "#F7FBF9", TEAL, fold=3)
    g.file_icon(12.5, 159, TEAL)
    g.text(33, 159.2, r"Candidate $y$", 10.35, TEAL, bold=True)
    g.text(33, 172.2, r"Records $z$", 9.25)

    g.group("compiler")
    # The public contract is compiled before any candidate evidence is read.
    g.poly([(123, 33), (230, 33), (222, 56), (131, 56)], "#E8F1F3", BLUE, 0.9)
    g.text(176.5, 44.5, "Contract compiler", 10.65, BLUE, "center", bold=True)
    g.arrow([(95.3, 45), (126.8, 45)])
    g.arrow([(176.5, 56.3), (176.5, 77.5)], BLUE)
    g.text(183.5, 66, r"Model $\mathcal{K}_q$", 9.05, BLUE)

    g.group("continuation-policy")
    g.box(118, 78, 117, 40, "white", TEAL, radius=3, width=1.05)
    g.text(176.5, 87.2, "Continuation policy", 10.85, TEAL, "center", bold=True)
    g.text(176.5, 100, "CAV-Plan or fixed order", 9.55, INK, "center")
    g.text(176.5, 111, r"State $S(E),\,D$", 9.05, MUTED, "center")
    g.arrow([(95.3, 99), (117.6, 99)])

    g.group("acquisition")
    g.box(118, 149, 117, 33, PALE_TEAL, TEAL, radius=3)
    g.text(176.5, 159.4, "Read or check", 10.75, TEAL, "center", bold=True)
    g.text(176.5, 172.5, "Shared file reads", 9.4, INK, "center")
    g.arrow([(95.3, 165.5), (117.6, 165.5)])
    g.arrow([(140, 118.3), (140, 148.5)], TEAL)
    g.text(145, 129.3, "action", 9.2, TEAL)
    g.arrow([(213, 148.7), (213, 118.5)], TEAL)
    g.text(208, 138.8, "outcome", 9.2, TEAL, "right")

    g.group("budgeted-audit")
    g.box(272, 30.5, 235, 31, "#F1EFF6", "#B4A9C3", radius=2.2)
    g.text(279, 40.7, "Budgeted audit", 10.65, VIOLET, bold=True)
    g.text(279, 52.8, "Maximize coverage", 9.05, MUTED)
    g.line([(372, 35), (372, 57)], "#C8C2D2", 0.65)
    g.file_icon(381, 38, VIOLET)
    g.text(400.5, 46.2, "Decision and evidence", 10.1, INK)
    g.arrow([(235.3, 86.5), (251, 86.5), (251, 46), (271.6, 46)], VIOLET)

    g.group("economic-mode")
    g.text(272, 76, "Economic execution", 10.95, INK, bold=True)
    g.text(507, 76, "Minimize expected cost", 9.05, MUTED, "right")
    g.line([(272, 83.5), (507, 83.5)], "#C9C1D5", 0.65)

    g.group("certificate-replay")
    g.box(275, 92, 105, 32, PALE_TEAL, TEAL, radius=2.4)
    g.text(327.5, 102.5, "Replay certificate", 10.55, TEAL, "center", bold=True)
    g.text(327.5, 115.3, "Fresh evidence reads", 9.25, INK, "center")
    g.arrow([(235.3, 104.7), (274.6, 104.7)], TEAL)

    g.group("native-recomputation")
    g.box(275, 159, 105, 26, PALE_OCHRE, OCHRE, radius=2.4)
    g.text(327.5, 172, "Native recomputation", 10.0, OCHRE, "center", bold=True)
    g.arrow([(235.3, 114), (251, 114), (251, 172), (274.6, 172)], OCHRE)
    g.arrow([(320, 124.3), (320, 158.5)], OCHRE)
    g.text(325.5, 135, "Verified rejection", 9.25, OCHRE)
    g.text(325.5, 147, "or core replay failure", 9.25, OCHRE)

    g.group("consumer")
    g.box(444, 92, 63, 32, PALE_VIOLET, VIOLET, radius=2.4)
    g.text(475.5, 108, r"Consumer $g$", 10.3, VIOLET, "center", bold=True)
    g.arrow([(380.3, 107), (443.6, 107)], TEAL)
    g.text(412, 99, "accept", 9.1, TEAL, "center")
    g.text(412, 115.8, "bound bytes", 9.1, TEAL, "center")
    g.arrow([(380.3, 172), (475.5, 172), (475.5, 124.5)], OCHRE)
    g.text(425.5, 181.2, "native output", 9.1, OCHRE, "center")
    g.write(out,"fig01-protocol","Contract-guided artifact reuse",
        "The public compiler builds a finite model from the request contract. A fixed or adaptive continuation policy "
        "updates compatible states and acquired actions using observations from the candidate. "
        "Budgeted audits return decisions and evidence. In economic execution the policy can "
        "select native recomputation directly. Independent replay releases accepted bytes "
        "to the consumer. A verified rejection leads to native recomputation. A failed replay "
        "leads to recomputation in the core driver and a reported failure in the external driver.",
        {"sources":["paper/sections/method.tex","src/sciready_cf/active/planner.py",
                    "src/sciready_cf/active/runner.py","src/sciready_cf/active/external_workflows.py"],
         "scope":"Single-request protocol. Budgeted and economic continuations are alternative objectives."})


def recorded_example(root):
    """Read all three paths for the same task, initial observations and unit allowance."""
    needle = EXAMPLE.encode("ascii")
    def matches(path):
        with (root/path).open("rb") as stream:
            for line in stream:
                if needle in line:
                    row = json.loads(line)
                    if row["task_id"] == EXAMPLE and row["metric"] == "unit" and row["budget_index"] == 3:
                        yield row

    grid = next(row for row in matches(GRID_LOG) if row["method"] == "static")
    paired = {row["result"]["method"]:row["result"] for row in matches(PAIR_LOG)
              if row["cache_mode"] == "preloaded" and row["repeat"] == 0}
    records = [grid,paired["static"],paired["CAV-Plan"]]
    observations = [r["certificate"]["observations"] for r in records]
    initials = [[(o["action"],o["outcome"]) for o in obs if o["initial"]] for obs in observations]
    assert initials[0] == initials[1] == initials[2]
    assert [a for a,_ in initials[0]] == ["a07","a02"]
    paths = [[o["action"] for o in obs if not o["initial"]] for obs in observations]
    outcomes = [r["decision"] for r in records]
    assert paths == [["a00","a03","a01"],["a00","a03","a04"],["a03","a04"]]
    assert outcomes == ["defer","reject","reject"] and all(r["verification"]["valid"] for r in records)
    for obs in observations[1:]:
        check = obs[-1]["witness"]["check"]
        assert check["obligations"]["identity"] is False and check["counterexamples"]["identity"] == [1]
    directory = root/"data/active/main/records"/grid["certificate"]["run"]
    wanted = json.loads((directory/"inputs.json").read_text(encoding="utf-8"))["entity"]
    found = json.loads((directory/"artifact.json").read_text(encoding="utf-8"))[0]["gauge"]
    return paths, outcomes, wanted, found


def trace_action(g, cx, cy, number, action):
    half_width, half_height = 56, 8.8
    left, right = cx-half_width, cx+half_width
    if action == "a04":
        g.poly([(left+6, cy-half_height), (right-6, cy-half_height), (right, cy),
                (right-6, cy+half_height), (left+6, cy+half_height), (left, cy)],
               PALE_TEAL, TEAL, 0.9)
        label, color = "Check gauge ID", TEAL
    else:
        g.document(left, cy-half_height, 2*half_width, 2*half_height,
                   PALE_BLUE, "#7796AD", fold=5)
        label, color = "Read " + ROLE_NAMES[action].lower(), INK
    g.text(left+10, cy, str(number), 9.35, color, "center", bold=True)
    g.line([(left+19, cy-5.1), (left+19, cy+5.1)], "#9FB4BC", 0.6)
    g.text(cx+9, cy, label, 9.95, color, "center", bold=(action=="a04"))


def policy_trace(out, root):
    paths, outcomes, wanted, found = recorded_example(root)
    g = Drawing(185)
    g.group("shared-start")
    g.box(2, 2, 516, 20.5, "#F6F8FA", "#BDCAD1", radius=2, width=0.65)
    g.text(10, 12.5, "CAMELS discharge and area", 10.85, INK, bold=True)
    g.line([(165, 6.2), (165, 18.2)], "#BDCAD1", 0.65)
    g.text(176, 12.5, "Start with receipt and input record", 9.85, INK)
    g.line([(397, 6.2), (397, 18.2)], "#BDCAD1", 0.65)
    g.text(507.5, 12.5, "3 additional actions", 10.25, INK, "right", bold=True)

    g.group("policy-panels")
    g.panel(2, 27.5, 321, 132, "(a)  Fixed orders", "#F8FAFC", "#E6EDF4", "#AABCCB")
    g.panel(330, 27.5, 188, 132, "(b)  Adaptive order", "#F7FAF8", "#E2EEE8", "#A1BCAD")
    g.line([(162.5, 52.5), (162.5, 153.5)], "#CCD7DD", 0.6)

    columns = [(82, "Nine-point AUC order"), (243, "Budget-specific order"), (424, "CAV-Plan")]
    action_y = [74, 99.5, 125]
    for i, ((cx, heading), actions, verdict) in enumerate(zip(columns, paths, outcomes)):
        g.group(f"policy-path-{i+1}")
        g.text(cx, 55.5, heading, 10.55, TEAL if i==2 else BLUE, "center", bold=True)
        for index, action in enumerate(actions):
            cy = action_y[index]
            trace_action(g, cx, cy, index+1, action)
            if index+1 < len(actions):
                g.arrow([(cx, cy+9), (cx, action_y[index+1]-9.2)], SLATE, 0.85)
        # A decision follows the last acquired action immediately on each path.
        decision_y = action_y[len(actions)-1] + 24.2
        reject = verdict == "reject"
        color = OCHRE if reject else SLATE
        g.arrow([(cx, action_y[len(actions)-1]+9), (cx, decision_y-8.4)], color, 0.9)
        g.box(cx-31, decision_y-8, 62, 16, PALE_OCHRE if reject else "#EBEFF2",
              color, radius=8, width=0.85)
        g.text(cx, decision_y, verdict.title(), 10.5, color, "center", bold=True)
        if i == 2:
            g.text(cx, 144.5, "One action unused", 9.25, MUTED, "center", italic=True)

    g.group("observed-witness")
    g.box(2, 164.5, 516, 18.3, "#FAF4EA", "#CAB49D", radius=2, width=0.65)
    g.text(10, 173.7, "Failed gauge check", 10.0, OCHRE, bold=True)
    g.line([(101, 167.5), (101, 179.5)], "#D6C6B4", 0.65)
    g.text(112, 173.7, "Requested gauge", 9.4, MUTED)
    g.text(185, 173.7, wanted, 10.15, INK, bold=True)
    g.text(254, 173.5, "≠", 12.4, OCHRE, "center", bold=True)
    g.text(278, 173.7, "Gauge in artifact row 1", 9.4, MUTED)
    g.text(388, 173.7, found, 10.15, OCHRE, bold=True)
    g.write(out,"fig02-policy-trace","Three policies on one CAMELS request",
        f"CAMELS requested gauge {wanted}. The first artifact row contains {found}. "
        "The two panels share the receipt, input record and three-action allowance. In panel (a), the nine-point "
        "fixed order reads the run record, artifact and configurations and defers. The "
        "budget-specific fixed order reads the run record and artifact, then rejects on the "
        "gauge-ID check. In panel (b), CAV-Plan reads the artifact and rejects on the same check at action two.",
        {"sources":[GRID_LOG,PAIR_LOG,"src/sciready_cf/active/contracts.py"],
         "task_id":EXAMPLE,"workflow":"H01-Q-AREA","metric":"unit","allowance":3,
         "paired_record":{"repeat":0,"cache_mode":"preloaded"},
         "initial":["receipt","inputs"],"requested_gauge":wanted,"artifact_first_gauge":found,
         "paths":paths,"decisions":outcomes,"ordering":["nine-point model static",
          "budget-specific fixed with common stop","CAV-Plan"]})


def build_protocol(output_dir=None, project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    out = Path(output_dir) if output_dir else root/"paper/figures"
    out.mkdir(parents=True,exist_ok=True)
    font_manager.findfont(font_manager.FontProperties(family=FONT),fallback_to_default=False)
    with plt.rc_context({"font.family":FONT,"mathtext.fontset":"custom","mathtext.rm":FONT,
                         "mathtext.it":FONT+":italic","mathtext.bf":FONT+":bold",
                         "mathtext.sf":FONT,"mathtext.cal":FONT+":italic","mathtext.tt":FONT,
                         "mathtext.fallback":None,"pdf.fonttype":42,"svg.fonttype":"none",
                         "svg.hashsalt":"workflow-artifact-reuse","savefig.facecolor":"white"}):
        protocol(out)
        policy_trace(out,root)
    return {"output":str(out)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir",nargs="?")
    parser.add_argument("--project-root",type=Path)
    args = parser.parse_args()
    print(build_protocol(args.output_dir,args.project_root))
