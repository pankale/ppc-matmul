"""
Scalable parallel-cascade photonic circuits built from `OpticalMatmulCell2x2`.

This module now provides a generated NxN architecture (N even), while keeping
the existing 2x2 API used by `matmul_2x2.py`.

Architecture (parallel block-diagonal)
--------------------------------------
Each branch is a 2x2 cascade:
    MZI(stage A) -> MZI(stage B)

For N modes there are N/2 independent branches in parallel, so the circuit
transfer is block diagonal with N/2 identical-format 2x2 blocks.
"""

from ipkiss3 import all as i3

from optical_matmul_cell import OpticalMatmulCell2x2


def _branch_electrical_port_map(instance: str, prefix: str) -> dict[str, str]:
    """Expose one 2x2 branch heater ports with a deterministic name prefix."""
    return {
        f"{instance}:elec_top_1": f"elec_{prefix}_top_1",
        f"{instance}:elec_top_2": f"elec_{prefix}_top_2",
        f"{instance}:elec_bot_1": f"elec_{prefix}_bot_1",
        f"{instance}:elec_bot_2": f"elec_{prefix}_bot_2",
    }


class ProgrammableCascade2x2Mesh(i3.Circuit):
    """
    Backward-compatible programmable 2x2 cascade used by matmul_2x2.py.

    Optical ports: in1, in2, out1, out2
    Electrical ports:
      - elec_a_top_1/2, elec_a_bot_1/2
      - elec_b_top_1/2, elec_b_bot_1/2
    """

    _name_prefix = "PROG2X2"
    arm_a = i3.PositiveNumberProperty(default=120.0, doc="First MZI arm length [um].")
    arm_b = i3.PositiveNumberProperty(default=145.0, doc="Second MZI arm length [um].")
    coupler_a = i3.PositiveNumberProperty(default=10.0, doc="First DC straight_length [um].")
    coupler_b = i3.PositiveNumberProperty(default=10.0, doc="Second DC straight_length [um].")
    stage_sep = i3.PositiveNumberProperty(default=220.0, doc="East offset of stage-B MZI [um].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _default_specs(self):
        br = self.bend_radius
        mzi_a = OpticalMatmulCell2x2(
            name=self.name + "_a",
            arm_length=self.arm_a,
            coupler_straight=self.coupler_a,
        )
        mzi_b = OpticalMatmulCell2x2(
            name=self.name + "_b",
            arm_length=self.arm_b,
            coupler_straight=self.coupler_b,
        )
        return [
            i3.Inst("mzi_a", mzi_a),
            i3.Inst("mzi_b", mzi_b),
            i3.Place("mzi_a", (0, 0)),
            i3.Place("mzi_b", (self.stage_sep, 0), relative_to="mzi_a"),
            i3.ConnectManhattan(
                [("mzi_a:out1", "mzi_b:in1"), ("mzi_a:out2", "mzi_b:in2")],
                bend_radius=br,
                min_straight=0,
            ),
        ]

    def _default_exposed_ports(self):
        ports = {
            "mzi_a:in1": "in1",
            "mzi_a:in2": "in2",
            "mzi_b:out1": "out1",
            "mzi_b:out2": "out2",
        }
        ports.update(_branch_electrical_port_map("mzi_a", "a"))
        ports.update(_branch_electrical_port_map("mzi_b", "b"))
        return ports


class ProgrammableParallelCascadeNxN(i3.Circuit):
    """
    Scalable N x N parallel cascade (N must be even).

    - Number of branches = N/2.
    - Each branch is a two-stage 2x2 MZI cascade.
    - Optical ports are exposed as:
        in{branch}_{lane}, out{branch}_{lane}
      where lane ∈ {0, 1}.
    - Electrical ports are exposed for each stage and branch:
        elec_a{branch}_{top|bot}_{1|2}
        elec_b{branch}_{top|bot}_{1|2}
    """

    _name_prefix = "MATMULNXN"
    n_modes = i3.PositiveNumberProperty(default=4.0, doc="Total optical modes (even integer).")
    arm_a = i3.PositiveNumberProperty(default=120.0, doc="Stage-A MZI arm length [um].")
    arm_b = i3.PositiveNumberProperty(default=145.0, doc="Stage-B MZI arm length [um].")
    coupler_a = i3.PositiveNumberProperty(default=10.0, doc="Stage-A DC straight_length [um].")
    coupler_b = i3.PositiveNumberProperty(default=10.0, doc="Stage-B DC straight_length [um].")
    stage_sep = i3.PositiveNumberProperty(default=220.0, doc="East offset of stage-B MZI [um].")
    branch_sep = i3.PositiveNumberProperty(default=120.0, doc="Vertical gap between branches [um].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _default_specs(self):
        n_modes = int(round(float(self.n_modes)))
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2 (got {self.n_modes})")
        n_branches = n_modes // 2

        br = self.bend_radius
        mzi_a = OpticalMatmulCell2x2(
            name=self.name + "_stage_a",
            arm_length=self.arm_a,
            coupler_straight=self.coupler_a,
        )
        mzi_b = OpticalMatmulCell2x2(
            name=self.name + "_stage_b",
            arm_length=self.arm_b,
            coupler_straight=self.coupler_b,
        )

        names_a = [f"mzi_a{i}" for i in range(n_branches)]
        names_b = [f"mzi_b{i}" for i in range(n_branches)]
        specs = [
            i3.Inst(names_a, mzi_a),
            i3.Inst(names_b, mzi_b),
        ]

        for i in range(n_branches):
            y = i * self.branch_sep
            specs.append(i3.Place(f"mzi_a{i}", (0, y)))
            specs.append(i3.Place(f"mzi_b{i}", (self.stage_sep, 0), relative_to=f"mzi_a{i}"))

        links = []
        for i in range(n_branches):
            links.append((f"mzi_a{i}:out1", f"mzi_b{i}:in1"))
            links.append((f"mzi_a{i}:out2", f"mzi_b{i}:in2"))
        specs.append(i3.ConnectManhattan(links, bend_radius=br, min_straight=0))
        return specs

    def _default_exposed_ports(self):
        n_modes = int(round(float(self.n_modes)))
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2 (got {self.n_modes})")
        n_branches = n_modes // 2

        ports = {}
        for i in range(n_branches):
            ports[f"mzi_a{i}:in1"] = f"in{i}_0"
            ports[f"mzi_a{i}:in2"] = f"in{i}_1"
            ports[f"mzi_b{i}:out1"] = f"out{i}_0"
            ports[f"mzi_b{i}:out2"] = f"out{i}_1"
            ports.update(_branch_electrical_port_map(f"mzi_a{i}", f"a{i}"))
            ports.update(_branch_electrical_port_map(f"mzi_b{i}", f"b{i}"))
        return ports


class OpticalCascadeOneBranch2x2(i3.Circuit):
    """Single pair of modes: one branch from the scalable architecture."""

    _name_prefix = "CASCADE2X2"
    arm_a = i3.PositiveNumberProperty(default=120.0)
    arm_b = i3.PositiveNumberProperty(default=145.0)
    stage_sep = i3.PositiveNumberProperty(default=220.0, doc="East offset of stage-B MZI [um].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _default_specs(self):
        # Kept explicit to avoid changing existing behavior.
        br = self.bend_radius
        a = OpticalMatmulCell2x2(name=self.name + "_a", arm_length=self.arm_a)
        b = OpticalMatmulCell2x2(name=self.name + "_b", arm_length=self.arm_b)
        return [
            i3.Inst("mzi_a", a),
            i3.Inst("mzi_b", b),
            i3.Place("mzi_a", (0, 0)),
            i3.Place("mzi_b", (self.stage_sep, 0), relative_to="mzi_a"),
            i3.ConnectManhattan(
                [("mzi_a:out1", "mzi_b:in1"), ("mzi_a:out2", "mzi_b:in2")],
                bend_radius=br,
                min_straight=0,
            ),
        ]

    def _default_exposed_ports(self):
        return {
            "mzi_a:in1": "in1",
            "mzi_a:in2": "in2",
            "mzi_b:out1": "out1",
            "mzi_b:out2": "out2",
        }


class OpticalMatmulParallelCascade4x4(ProgrammableParallelCascadeNxN):
    """Named 4x4 wrapper around the scalable NxN generator."""

    _name_prefix = "MATMUL4X4"
    n_modes = i3.PositiveNumberProperty(default=4.0)


class OpticalMatmulParallelCascade8x8(ProgrammableParallelCascadeNxN):
    """Named 8x8 wrapper around the scalable NxN generator."""

    _name_prefix = "MATMUL8X8"
    n_modes = i3.PositiveNumberProperty(default=8.0)


class ProgrammableDenseClements4x4(i3.Circuit):
    """
    True dense 4x4 mesh (Clements topology) with 6 programmable MZIs.

    Column order:
      col0: mzi_12, mzi_34
      col1: mzi_23
      col2: mzi_12b, mzi_34b
      col3: mzi_23b

    This is the one-go dense topology (all modes can interfere), unlike the
    parallel block-diagonal cascade classes above.
    """

    _name_prefix = "DENSE4X4"

    coupler_12 = i3.PositiveNumberProperty(default=10.0)
    coupler_23 = i3.PositiveNumberProperty(default=10.0)
    coupler_34 = i3.PositiveNumberProperty(default=10.0)
    coupler_12b = i3.PositiveNumberProperty(default=10.0)
    coupler_23b = i3.PositiveNumberProperty(default=10.0)
    coupler_34b = i3.PositiveNumberProperty(default=10.0)

    arm_12 = i3.PositiveNumberProperty(default=120.0)
    arm_23 = i3.PositiveNumberProperty(default=120.0)
    arm_34 = i3.PositiveNumberProperty(default=120.0)
    arm_12b = i3.PositiveNumberProperty(default=120.0)
    arm_23b = i3.PositiveNumberProperty(default=120.0)
    arm_34b = i3.PositiveNumberProperty(default=120.0)

    stage_sep = i3.PositiveNumberProperty(default=220.0, doc="X offset between columns [um].")
    mode_sep = i3.PositiveNumberProperty(default=80.0, doc="Vertical pitch between mode pairs [um].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _default_specs(self):
        sep = self.stage_sep
        dy = self.mode_sep
        br = self.bend_radius

        mzi_12 = OpticalMatmulCell2x2(
            name=self.name + "_12",
            coupler_straight=self.coupler_12,
            arm_length=self.arm_12,
        )
        mzi_23 = OpticalMatmulCell2x2(
            name=self.name + "_23",
            coupler_straight=self.coupler_23,
            arm_length=self.arm_23,
        )
        mzi_34 = OpticalMatmulCell2x2(
            name=self.name + "_34",
            coupler_straight=self.coupler_34,
            arm_length=self.arm_34,
        )
        mzi_12b = OpticalMatmulCell2x2(
            name=self.name + "_12b",
            coupler_straight=self.coupler_12b,
            arm_length=self.arm_12b,
        )
        mzi_23b = OpticalMatmulCell2x2(
            name=self.name + "_23b",
            coupler_straight=self.coupler_23b,
            arm_length=self.arm_23b,
        )
        mzi_34b = OpticalMatmulCell2x2(
            name=self.name + "_34b",
            coupler_straight=self.coupler_34b,
            arm_length=self.arm_34b,
        )

        return [
            # Column 0
            i3.Inst("mzi_12", mzi_12),
            i3.Inst("mzi_34", mzi_34),
            i3.Place("mzi_12", (0, dy)),
            i3.Place("mzi_34", (0, -dy)),
            # Column 1
            i3.Inst("mzi_23", mzi_23),
            i3.Place("mzi_23", (sep, 0)),
            # Column 2
            i3.Inst("mzi_12b", mzi_12b),
            i3.Inst("mzi_34b", mzi_34b),
            i3.Place("mzi_12b", (2 * sep, dy)),
            i3.Place("mzi_34b", (2 * sep, -dy)),
            # Column 3
            i3.Inst("mzi_23b", mzi_23b),
            i3.Place("mzi_23b", (3 * sep, 0)),
            # col0 -> col1 shared lanes (modes 2 and 3)
            i3.ConnectManhattan(
                [
                    ("mzi_12:out2", "mzi_23:in1"),
                    ("mzi_34:out1", "mzi_23:in2"),
                ],
                bend_radius=br,
                min_straight=0,
            ),
            # col0 -> col2 bypass lanes (modes 1 and 4)
            i3.ConnectManhattan(
                [
                    ("mzi_12:out1", "mzi_12b:in1"),
                    ("mzi_34:out2", "mzi_34b:in2"),
                ],
                bend_radius=br,
                min_straight=0,
            ),
            # col1 -> col2 shared lanes (modes 2 and 3)
            i3.ConnectManhattan(
                [
                    ("mzi_23:out1", "mzi_12b:in2"),
                    ("mzi_23:out2", "mzi_34b:in1"),
                ],
                bend_radius=br,
                min_straight=0,
            ),
            # col2 -> col3 shared lanes (modes 2 and 3)
            i3.ConnectManhattan(
                [
                    ("mzi_12b:out2", "mzi_23b:in1"),
                    ("mzi_34b:out1", "mzi_23b:in2"),
                ],
                bend_radius=br,
                min_straight=0,
            ),
        ]

    def _default_exposed_ports(self):
        ports = {
            # Optical
            "mzi_12:in1": "in1",
            "mzi_12:in2": "in2",
            "mzi_34:in1": "in3",
            "mzi_34:in2": "in4",
            "mzi_12b:out1": "out1",
            "mzi_23b:out1": "out2",
            "mzi_23b:out2": "out3",
            "mzi_34b:out2": "out4",
        }
        for name in ["12", "23", "34", "12b", "23b", "34b"]:
            ports.update(_branch_electrical_port_map(f"mzi_{name}", name))
        return ports


class ProgrammableDenseClementsNxN(i3.Circuit):
    """
    Generic dense Clements mesh for even N (uniform MZI geometry).

    This class is intended for scalable architecture experiments (e.g. 16x16),
    while `ProgrammableDenseClements4x4` remains the explicit reference layout.
    """

    _name_prefix = "DENSENXN"
    n_modes = i3.PositiveNumberProperty(default=16.0, doc="Even number of modes.")
    coupler = i3.PositiveNumberProperty(default=10.0, doc="Uniform coupler straight_length [um].")
    arm = i3.PositiveNumberProperty(default=120.0, doc="Uniform heated arm length [um].")
    stage_sep = i3.PositiveNumberProperty(default=220.0, doc="X offset between columns [um].")
    mode_sep = i3.PositiveNumberProperty(default=80.0, doc="Vertical spacing basis [um].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _column_pairs(self, col: int, n: int) -> list[tuple[int, int]]:
        start = 0 if (col % 2 == 0) else 1
        return [(m, m + 1) for m in range(start, n - 1, 2)]

    def _inst_name(self, col: int, a: int, b: int) -> str:
        return f"mzi_c{col}_m{a+1}_{b+1}"

    def _default_specs(self):
        n = int(round(float(self.n_modes)))
        if n < 2 or n % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2 (got {self.n_modes})")

        specs = []
        links = []
        source: dict[int, str] = {}

        for col in range(n - 1):
            pairs = self._column_pairs(col, n)
            # Place and instantiate all MZIs in this column.
            for (a, b) in pairs:
                nm = self._inst_name(col, a, b)
                mzi = OpticalMatmulCell2x2(
                    name=self.name + f"_{nm}",
                    coupler_straight=self.coupler,
                    arm_length=self.arm,
                )
                specs.append(i3.Inst(nm, mzi))
                # Vertical placement by pair center index.
                y = (((n - 1) / 2.0) - (a + 0.5)) * self.mode_sep
                specs.append(i3.Place(nm, (col * self.stage_sep, y)))

            # Add inter-column optical links and advance mode sources.
            new_source = dict(source)
            for (a, b) in pairs:
                nm = self._inst_name(col, a, b)
                if col > 0:
                    links.append((source[a], f"{nm}:in1"))
                    links.append((source[b], f"{nm}:in2"))
                new_source[a] = f"{nm}:out1"
                new_source[b] = f"{nm}:out2"
            source = new_source

        if links:
            specs.append(i3.ConnectManhattan(links, bend_radius=self.bend_radius, min_straight=0))
        return specs

    def _default_exposed_ports(self):
        n = int(round(float(self.n_modes)))
        if n < 2 or n % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2 (got {self.n_modes})")

        ports: dict[str, str] = {}
        source: dict[int, str] = {}

        # Inputs are always at column 0 (which pairs all modes for even N).
        for (a, b) in self._column_pairs(0, n):
            nm = self._inst_name(0, a, b)
            ports[f"{nm}:in1"] = f"in{a+1}"
            ports[f"{nm}:in2"] = f"in{b+1}"
            source[a] = f"{nm}:out1"
            source[b] = f"{nm}:out2"
            ports.update(_branch_electrical_port_map(nm, f"c0_m{a+1}_{b+1}"))

        # Build source map through remaining columns and expose electrical ports.
        for col in range(1, n - 1):
            pairs = self._column_pairs(col, n)
            new_source = dict(source)
            for (a, b) in pairs:
                nm = self._inst_name(col, a, b)
                new_source[a] = f"{nm}:out1"
                new_source[b] = f"{nm}:out2"
                ports.update(_branch_electrical_port_map(nm, f"c{col}_m{a+1}_{b+1}"))
            source = new_source

        for m in range(n):
            ports[source[m]] = f"out{m+1}"
        return ports


class ProgrammableDenseClements16x16(ProgrammableDenseClementsNxN):
    """Convenience 16x16 dense Clements wrapper."""

    _name_prefix = "DENSE16X16"
    n_modes = i3.PositiveNumberProperty(default=16.0)
