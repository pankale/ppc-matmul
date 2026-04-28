"""
Four-mode circuit: two **parallel** waveguide pairs; each pair cascades two
``OpticalMatmulCell2x2`` (arm_length La then Lb).

The simulated 4×4 S-matrix is **block diagonal** ``blkdiag(Sc, Sc)``, where ``Sc``
is the 2×2 scattering matrix of **one** branch as simulated by Caphe (two MZIs
in series **including** the interconnect waveguides). That is **not** the same as
multiplying standalone 2×2 S-matrices with ``@`` in NumPy (cascade rules are
handled inside Caphe).

This is different from ``numpy.kron(Sa, Sa) @ numpy.kron(Sb, Sb)``, which is pure
algebra on isolated 2×2 blocks and does not describe this layout.
"""

from ipkiss3 import all as i3

from optical_matmul_cell import OpticalMatmulCell2x2


class ProgrammableCascade2x2Mesh(i3.Circuit):
    """
    Programmable 2×2 cascade with **four** geometry knobs (no extra delay stubs):

    - ``arm_a``, ``arm_b``: heated-arm length in each MZI stage.
    - ``coupler_a``, ``coupler_b``: directional-coupler straight length per stage
      (changes coupling / splitting in ``SiDirectionalCouplerS`` compact models).

    Optical ports:  in1, in2, out1, out2
    Electrical ports (exposed for time-domain testbench driving):
        elec_a_top_1/2, elec_a_bot_1/2  — stage A heater terminals
        elec_b_top_1/2, elec_b_bot_1/2  — stage B heater terminals
    """

    _name_prefix = "PROG2X2"
    arm_a = i3.PositiveNumberProperty(default=120.0, doc="First MZI arm length [µm].")
    arm_b = i3.PositiveNumberProperty(default=145.0, doc="Second MZI arm length [µm].")
    coupler_a = i3.PositiveNumberProperty(default=10.0, doc="First DC straight_length [µm].")
    coupler_b = i3.PositiveNumberProperty(default=10.0, doc="Second DC straight_length [µm].")
    stage_sep = i3.PositiveNumberProperty(default=220.0, doc="East offset of second MZI from first [µm].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _default_specs(self):
        br = self.bend_radius
        mzi_a = OpticalMatmulCell2x2(
            name=self.name + "_a", arm_length=self.arm_a, coupler_straight=self.coupler_a
        )
        mzi_b = OpticalMatmulCell2x2(
            name=self.name + "_b", arm_length=self.arm_b, coupler_straight=self.coupler_b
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
        return {
            # Optical signal ports
            "mzi_a:in1": "in1",
            "mzi_a:in2": "in2",
            "mzi_b:out1": "out1",
            "mzi_b:out2": "out2",
            # Heater electrical ports — exposed so a time-domain testbench can
            # drive them with FunctionExcitation instead of using v_bias_dc.
            "mzi_a:elec_top_1": "elec_a_top_1",
            "mzi_a:elec_top_2": "elec_a_top_2",
            "mzi_a:elec_bot_1": "elec_a_bot_1",
            "mzi_a:elec_bot_2": "elec_a_bot_2",
            "mzi_b:elec_top_1": "elec_b_top_1",
            "mzi_b:elec_top_2": "elec_b_top_2",
            "mzi_b:elec_bot_1": "elec_b_bot_1",
            "mzi_b:elec_bot_2": "elec_b_bot_2",
        }


class OpticalCascadeOneBranch2x2(i3.Circuit):
    """Single pair of modes: MZI(La) → MZI(Lb) with routed interconnect."""

    _name_prefix = "CASCADE2X2"
    arm_a = i3.PositiveNumberProperty(default=120.0)
    arm_b = i3.PositiveNumberProperty(default=145.0)
    stage_sep = i3.PositiveNumberProperty(default=220.0, doc="East offset of second MZI from first [µm].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _default_specs(self):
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
        return {"mzi_a:in1": "in1", "mzi_a:in2": "in2", "mzi_b:out1": "out1", "mzi_b:out2": "out2"}


class OpticalMatmulParallelCascade4x4(i3.Circuit):
    """
    Two branches; each branch = MZI(La) → MZI(Lb). Exposes four inputs (two per
    branch at the first MZIs) and four outputs (two per branch at the second MZIs).
    """

    _name_prefix = "MATMUL4X4"
    arm_a = i3.PositiveNumberProperty(default=120.0)
    arm_b = i3.PositiveNumberProperty(default=145.0)
    branch_sep = i3.PositiveNumberProperty(default=120.0, doc="Vertical gap between the two parallel branches [µm].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _default_specs(self):
        la, lb = self.arm_a, self.arm_b
        dy = self.branch_sep
        br = self.bend_radius

        mzi_a = OpticalMatmulCell2x2(arm_length=la)
        mzi_b = OpticalMatmulCell2x2(arm_length=lb)

        return [
            i3.Inst(["mzi_a0", "mzi_a1"], mzi_a),
            i3.Inst(["mzi_b0", "mzi_b1"], mzi_b),
            i3.Place("mzi_a0", (0, 0)),
            i3.Place("mzi_a1", (0, dy)),
            # Second stage to the east; same x-offset for both branches
            i3.Place("mzi_b0", (220, 0), relative_to="mzi_a0"),
            i3.Place("mzi_b1", (220, 0), relative_to="mzi_a1"),
            i3.ConnectManhattan(
                [
                    ("mzi_a0:out1", "mzi_b0:in1"),
                    ("mzi_a0:out2", "mzi_b0:in2"),
                    ("mzi_a1:out1", "mzi_b1:in1"),
                    ("mzi_a1:out2", "mzi_b1:in2"),
                ],
                bend_radius=br,
                min_straight=0,
            ),
        ]

    def _default_exposed_ports(self):
        # Order matches numpy.kron row/column ordering for 2×2 blocks:
        # (branch0 modes, branch1 modes) → in1,in2 of a0, then in1,in2 of a1
        return {
            "mzi_a0:in1": "in0_0",
            "mzi_a0:in2": "in0_1",
            "mzi_a1:in1": "in1_0",
            "mzi_a1:in2": "in1_1",
            "mzi_b0:out1": "out0_0",
            "mzi_b0:out2": "out0_1",
            "mzi_b1:out1": "out1_0",
            "mzi_b1:out2": "out1_1",
        }
