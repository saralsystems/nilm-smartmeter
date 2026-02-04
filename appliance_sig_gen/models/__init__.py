from .base import BaseAppliance, SignatureOutput
from .resistive import ResistiveLoad
from .motor import InductionMotor
from .smps import SwitchedModePSU
from .thermostat import ThermostatCycling
from .multistate import MultiStateAppliance
from .inverter_drive import InverterDriven
# India-specific models
from .triac_fan import TriacFan
from .desert_cooler import DesertCooler
from .geyser import StorageGeyser
from .induction_cooktop import InductionCooktop
from .submersible_pump import SubmersiblePump
from .voltage_stabilizer import VoltageStabilizer
from .india_common import ImmersionRod, ROPurifier, SetTopBox, TubeLight, BLDCFan
