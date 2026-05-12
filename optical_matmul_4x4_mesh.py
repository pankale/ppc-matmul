"""
Programmable 4×4 photonic mesh — Clements decomposition topology.

Architecture
------------
A 4×4 unitary requires 6 MZIs (N(N-1)/2 for N=4).  The Clements rectangular
mesh arranges them in 4 columns (layers) so that no optical path crosses more
than N=4 MZIs in series, giving balanced insertion loss across all modes.

Layer layout (Clements, N=4):

  Mode 1 ──[MZI-A]────────[MZI-C]──────── Mode 1
  Mode 2 ──[MZI-A]──[MZI-B]──[MZI-C]──[MZI-D]── Mode 2
  Mode 3 ──────────[MZI-B]──────────[MZI-D]── Mode 3
  Mode 4 ──[MZI-E]────────[MZI-F]──────── Mode 4

More precisely, the 6 MZIs are placed as two interleaved layers:

  Layer 1 (even pairs):  MZI_12  acts on modes (1,2)
                         MZI_34  acts on modes (3,4)
  Layer 2 (odd pairs):   MZI_23  acts on modes (2,3)
  Layer 3 (even pairs):  MZI_12b acts on modes (1,2)
                         MZI_34b acts on modes (3,4)

This gives the standard 4-mode Clements mesh with 6 MZIs and full SU(4)
coverage (up to a global phase).

Port naming
-----------
Optical:    in1..in4   (west)   out1..out4 (east)
Electrical: elec_{mzi}_{top|bot}_{1|2}
            where mzi ∈ {12, 23, 34, 12b, 23b, 34b}

Each MZI exposes 4 electrical ports (top_1, top_2, bot_1, bot_2) for
time-domain testbench driving via FunctionExcitation.
"""

from ipkiss3 import all as i3

from optical_matmul_cell import OpticalMatmulCell2x2


class ProgrammableMesh4x4(i3.Circuit):
    """
    Programmable 4-mode unitary mesh (Clements, 6 MZIs).

    Geometry knobs (one set per MZI):
        coupler_{mzi}  — DC straight_length [µm]  (controls coupling ratio)
        arm_{mzi}      — heated arm length [µm]    (fixed; phase via voltage)

    Where mzi ∈ {12, 23, 34, 12b, 23b, 34b}.

    Optical ports:  in1, in2, in3, in4,  out1, out2, out3, out4
    Electrical ports (2 per heater terminal × 2 heaters × 6 MZIs = 24 total):
        elec_{mzi}_{top|bot}_{1|2}
    """

    _name_prefix = "MESH4X4"

    # --- coupler straight lengths (tune coupling ratio) ---
    coupler_12  = i3.PositiveNumberProperty(default=10.0)
    coupler_23  = i3.PositiveNumberProperty(default=10.0)
    coupler_34  = i3.PositiveNumberProperty(default=10.0)
    coupler_12b = i3.PositiveNumberProperty(default=10.0)
    coupler_23b = i3.PositiveNumberProperty(default=10.0)
    coupler_34b = i3.PositiveNumberProperty(default=10.0)

    # --- heated arm lengths (all equal by default) ---
    arm_12  = i3.PositiveNumberProperty(default=120.0)
    arm_23  = i3.PositiveNumberProperty(default=120.0)
    arm_34  = i3.PositiveNumberProperty(default=120.0)
    arm_12b = i3.PositiveNumberProperty(default=120.0)
    arm_23b = i3.PositiveNumberProperty(default=120.0)
    arm_34b = i3.PositiveNumberProperty(default=120.0)

    stage_sep   = i3.PositiveNumberProperty(default=220.0, doc="East offset between MZI columns [µm].")
    mode_sep    = i3.PositiveNumberProperty(default=80.0,  doc="Vertical pitch between mode pairs [µm].")
    bend_radius = i3.PositiveNumberProperty(default=10.0)

    def _default_specs(self):
        sep  = self.stage_sep
        dy   = self.mode_sep
        br   = self.bend_radius

        # Six MZI instances — one per Clements slot
        mzi_12  = OpticalMatmulCell2x2(name=self.name + "_12",  coupler_straight=self.coupler_12,  arm_length=self.arm_12)
        mzi_23  = OpticalMatmulCell2x2(name=self.name + "_23",  coupler_straight=self.coupler_23,  arm_length=self.arm_23)
        mzi_34  = OpticalMatmulCell2x2(name=self.name + "_34",  coupler_straight=self.coupler_34,  arm_length=self.arm_34)
        mzi_12b = OpticalMatmulCell2x2(name=self.name + "_12b", coupler_straight=self.coupler_12b, arm_length=self.arm_12b)
        mzi_23b = OpticalMatmulCell2x2(name=self.name + "_23b", coupler_straight=self.coupler_23b, arm_length=self.arm_23b)
        mzi_34b = OpticalMatmulCell2x2(name=self.name + "_34b", coupler_straight=self.coupler_34b, arm_length=self.arm_34b)

        # Clements column positions (x-offsets):
        #   Column 0:  mzi_12  (modes 1-2, y=dy),  mzi_34  (modes 3-4, y=-dy)
        #   Column 1:  mzi_23  (modes 2-3, y=0)
        #   Column 2:  mzi_12b (modes 1-2, y=dy),  mzi_34b (modes 3-4, y=-dy)
        #   Column 3:  mzi_23b (modes 2-3, y=0)
        return [
            # --- column 0 ---
            i3.Inst("mzi_12",  mzi_12),
            i3.Inst("mzi_34",  mzi_34),
            i3.Place("mzi_12",  (0,    dy)),
            i3.Place("mzi_34",  (0,   -dy)),

            # --- column 1 ---
            i3.Inst("mzi_23",  mzi_23),
            i3.Place("mzi_23",  (sep,   0)),

            # --- column 2 ---
            i3.Inst("mzi_12b", mzi_12b),
            i3.Inst("mzi_34b", mzi_34b),
            i3.Place("mzi_12b", (2*sep,  dy)),
            i3.Place("mzi_34b", (2*sep, -dy)),

            # --- column 3 ---
            i3.Inst("mzi_23b", mzi_23b),
            i3.Place("mzi_23b", (3*sep,  0)),

            # --- interconnects: column 0 → column 1 ---
            # mzi_12:out2 → mzi_23:in1  (mode 2 shared)
            # mzi_34:out1 → mzi_23:in2  (mode 3 shared)
            i3.ConnectManhattan(
                [
                    ("mzi_12:out2",  "mzi_23:in1"),
                    ("mzi_34:out1",  "mzi_23:in2"),
                ],
                bend_radius=br, min_straight=0,
            ),

            # --- passthrough: column 0 → column 2 (modes 1 and 4, bypassing column 1) ---
            # mzi_12:out1 → mzi_12b:in1  (mode 1, bypasses mzi_23)
            # mzi_34:out2 → mzi_34b:in2  (mode 4, bypasses mzi_23)
            i3.ConnectManhattan(
                [
                    ("mzi_12:out1",  "mzi_12b:in1"),
                    ("mzi_34:out2",  "mzi_34b:in2"),
                ],
                bend_radius=br, min_straight=0,
            ),

            # --- interconnects: column 1 → column 2 ---
            # mzi_23:out1 → mzi_12b:in2  (mode 2)
            # mzi_23:out2 → mzi_34b:in1  (mode 3)
            i3.ConnectManhattan(
                [
                    ("mzi_23:out1",  "mzi_12b:in2"),
                    ("mzi_23:out2",  "mzi_34b:in1"),
                ],
                bend_radius=br, min_straight=0,
            ),

            # --- interconnects: column 2 → column 3 ---
            # mzi_12b:out2 → mzi_23b:in1 (mode 2)
            # mzi_34b:out1 → mzi_23b:in2 (mode 3)
            i3.ConnectManhattan(
                [
                    ("mzi_12b:out2", "mzi_23b:in1"),
                    ("mzi_34b:out1", "mzi_23b:in2"),
                ],
                bend_radius=br, min_straight=0,
            ),
        ]

    def _default_exposed_ports(self):
        return {
            # --- optical inputs (west) ---
            "mzi_12:in1":  "in1",
            "mzi_12:in2":  "in2",   # NOTE: in2 of mzi_12 = mode 2 west face
            "mzi_34:in1":  "in3",
            "mzi_34:in2":  "in4",

            # --- optical outputs (east) ---
            "mzi_23b:out1": "out2",
            "mzi_23b:out2": "out3",
            "mzi_12b:out1": "out1",
            "mzi_34b:out2": "out4",

            # --- electrical: MZI 12 ---
            "mzi_12:elec_top_1":  "elec_12_top_1",
            "mzi_12:elec_top_2":  "elec_12_top_2",
            "mzi_12:elec_bot_1":  "elec_12_bot_1",
            "mzi_12:elec_bot_2":  "elec_12_bot_2",
            # --- electrical: MZI 23 ---
            "mzi_23:elec_top_1":  "elec_23_top_1",
            "mzi_23:elec_top_2":  "elec_23_top_2",
            "mzi_23:elec_bot_1":  "elec_23_bot_1",
            "mzi_23:elec_bot_2":  "elec_23_bot_2",
            # --- electrical: MZI 34 ---
            "mzi_34:elec_top_1":  "elec_34_top_1",
            "mzi_34:elec_top_2":  "elec_34_top_2",
            "mzi_34:elec_bot_1":  "elec_34_bot_1",
            "mzi_34:elec_bot_2":  "elec_34_bot_2",
            # --- electrical: MZI 12b ---
            "mzi_12b:elec_top_1": "elec_12b_top_1",
            "mzi_12b:elec_top_2": "elec_12b_top_2",
            "mzi_12b:elec_bot_1": "elec_12b_bot_1",
            "mzi_12b:elec_bot_2": "elec_12b_bot_2",
            # --- electrical: MZI 23b ---
            "mzi_23b:elec_top_1": "elec_23b_top_1",
            "mzi_23b:elec_top_2": "elec_23b_top_2",
            "mzi_23b:elec_bot_1": "elec_23b_bot_1",
            "mzi_23b:elec_bot_2": "elec_23b_bot_2",
            # --- electrical: MZI 34b ---
            "mzi_34b:elec_top_1": "elec_34b_top_1",
            "mzi_34b:elec_top_2": "elec_34b_top_2",
            "mzi_34b:elec_bot_1": "elec_34b_bot_1",
            "mzi_34b:elec_bot_2": "elec_34b_bot_2",
        }
