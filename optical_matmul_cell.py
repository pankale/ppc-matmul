"""
Two-by-two optical *mesh cell* for coherent linear optics (si_fab demo PDK).

A pair of directional couplers with two interferometer arms is the usual
building block of Reck/Clements photonic meshes. Its four-port scattering matrix
acts on two input mode amplitudes like a 2×2 complex matrix on a vector.

Follows the ``i3.Circuit`` style from Luceda Academy *Circuit layout*:
https://academy.lucedaphotonics.com/training/getting_started/2_circuit_layout/
"""

from si_fab import all as pdk
from ipkiss3 import all as i3


def _heated_straight(name: str, length: float) -> pdk.HeatedWaveguide:
    cell = pdk.HeatedWaveguide(name=name)
    cell.Layout(shape=[(0.0, 0.0), (length, 0.0)])
    return cell


class OpticalMatmulCell2x2(i3.Circuit):
    """
    Directional-coupler MZI with two optical inputs and two optical outputs.

    Ports ``in1`` / ``in2`` are the western ports of the first coupler;
    ``out1`` / ``out2`` are the eastern ports of the second coupler.
    """

    _name_prefix = "MATMUL2X2"

    dc = i3.ChildCellProperty(doc="Directional coupler (50:50 target at design λ).")
    coupler_straight = i3.PositiveNumberProperty(
        default=10.0, doc="Straight section length of the S-shaped directional coupler [µm] (tunes coupling)."
    )
    arm_length = i3.PositiveNumberProperty(default=120.0, doc="Length of each heated arm [µm].")
    bend_radius = i3.PositiveNumberProperty(default=10.0, doc="Manhattan connector bend radius [µm].")

    arm_top = i3.ChildCellProperty(doc="Top (in2) arm waveguide.")
    arm_bot = i3.ChildCellProperty(doc="Bottom (in1) arm waveguide.")

    def _default_dc(self):
        return pdk.SiDirectionalCouplerS(straight_length=self.coupler_straight)

    def _default_arm_top(self):
        return _heated_straight(self.name + "_arm_top", self.arm_length)

    def _default_arm_bot(self):
        return _heated_straight(self.name + "_arm_bot", self.arm_length)

    def _default_specs(self):
        br = self.bend_radius
        return [
            i3.Inst(["dc_in", "dc_out"], self.dc),
            i3.Inst("arm_top", self.arm_top),
            i3.Inst("arm_bot", self.arm_bot),
            i3.Place("dc_in", (0, 0)),
            i3.Place("arm_top:in", (2 * br, 2 * br), relative_to="dc_in:out2"),
            i3.Place("arm_bot:in", (2 * br, -2 * br), relative_to="dc_in:out1"),
            i3.Place("dc_out:in1", (2 * br, 2 * br), relative_to="arm_bot:out"),
            i3.Place("dc_out:in2", (2 * br, -2 * br), relative_to="arm_top:out"),
            i3.ConnectManhattan(
                [
                    ("dc_in:out1", "arm_bot:in"),
                    ("dc_in:out2", "arm_top:in"),
                    ("arm_bot:out", "dc_out:in1"),
                    ("arm_top:out", "dc_out:in2"),
                ],
                bend_radius=br,
                min_straight=0,
            ),
        ]

    def _default_exposed_ports(self):
        return {
            "dc_in:in1": "in1",
            "dc_in:in2": "in2",
            "dc_out:out1": "out1",
            "dc_out:out2": "out2",
            "arm_bot:elec1": "elec_bot_1",
            "arm_bot:elec2": "elec_bot_2",
            "arm_top:elec1": "elec_top_1",
            "arm_top:elec2": "elec_top_2",
        }
