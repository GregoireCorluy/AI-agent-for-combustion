
## Import


import cantera as ct
import numpy as np
import yaml
import itertools
import logging
import os
import pickle
import shutil
from datetime import date
import pymars.pymars as pymars
import pymars.drgep as drgep
import pymars.pfa as pfa
import pymars.drg as drg
from .parameters import InputParameters, FuelComponent
from pymars.drgep import retrieve_next_ID

## Pymars log

#logging.basicConfig(level=logging.INFO)

def create_range(start, end, step):
    if start == end:
        return np.array([start])

    values = np.arange(start, end, step)

    if values[-1] != end:
        values = np.append(values, end)

    return values

class AgentToolMechReduction():

    def __init__(self):
             
        ## Inputs

        self.path = 'data/detailed_mechanisms/'
        self.max_error_IDT = [5, 10, 20] #%
        self.oxidizer = {'O2': 1.0, 'N2': 3.76}
        self.autoignition_kind = 'constant volume'
        self.num_threads=1
        self.method='DRGEP'
        self.sensitivity=False

        self.setup_directories()

    def setup_directories(self):
        """Create required directories and clean temporary files."""

        os.makedirs("outputs/reduced_mechanisms/meta", exist_ok=True)
        os.makedirs("outputs/reduced_mechanisms/metrics", exist_ok=True)
        os.makedirs("temp", exist_ok=True)

        # Clean temporary files and folders from previous runs. pymars creates
        # temp/simulation_cache/<hash>/ during a reduction, so folders must be removed too.
        for item in os.listdir("temp"):
            item_path = os.path.join("temp", item)
            if os.path.isdir(item_path) and not os.path.islink(item_path):
                shutil.rmtree(item_path)
            else:
                os.remove(item_path)

    def get_data_IDT(self, input_parameters: InputParameters):
                # Create inputs dictionary

        mechanism = input_parameters.mechanism

        #fuel = ...

        temperature_autoignition_start = input_parameters.temperature_autoignition_start
        temperature_autoignition_end = input_parameters.temperature_autoignition_end

        pressure_start = input_parameters.pressure_start
        pressure_end = input_parameters.pressure_end

        equivalence_ratio_start = input_parameters.equivalence_ratio_start
        equivalence_ratio_end = input_parameters.equivalence_ratio_end

        model = self.path + mechanism + '.yaml'
        targets = input_parameters.target_species
        retained = input_parameters.retained_species
        # add fuel, N2, Ar and He as default retained species (check if in mechanism)

        #Here for the moment can only handle one mixture
        # sweep every 25% if two fuels defined
        fuel = create_fuel_sweep(input_parameters.fuel) #[{component.species: component.fraction for component in input_parameters.fuel}] #Need to modify later to explore different fuel compositions
        # steps of 200K
        temperature_IDT = create_range(
            temperature_autoignition_start,
            temperature_autoignition_end,
            200,
        )
        #steps of 5 or 10 bar, is smaller just take two extrimities
        pressure = create_range(pressure_start, pressure_end, 10)
        # steps of 0.5 and take extrimities if less than that
        equivalence_ratio = create_range(equivalence_ratio_start, equivalence_ratio_end, 0.5)

        print("\n" + "=" * 60)
        print("DRGEP REDUCTION CONDITIONS")
        print("=" * 60)

        print(f"Mechanism          : {mechanism}.yaml")
        print(f"Fuel               : {fuel}")
        print(f"Retained species   : {retained}")
        print(f"Target species     : {targets}")
        print(f"Autoignition temperature [K]: {temperature_IDT}")
        print(f"Pressure [bar]     : {pressure}")
        print(f"Equivalence ratio  : {equivalence_ratio}")
        print(f"Maximum error      : {self.max_error_IDT}%")

        print("=" * 60 + "\n")

        cond_list_IDT = []

        for P, T, fx, phi in itertools.product(pressure, temperature_IDT, fuel, equivalence_ratio):
             
                    condition = {
                        'kind': self.autoignition_kind,
                        'pressure': P,
                        'temperature': T,
                        'fuel': fx,
                        'oxidizer': self.oxidizer,
                        'equivalence-ratio': phi
                        }
                    cond_list_IDT.append(condition)
            
        data_list = []

        for error_IDT in self.max_error_IDT:
            data = { 'model': model,
                        'targets': targets, 
                        'retained-species': retained, 
                        'method': self.method,
                        'error': error_IDT,
                        'sensitivity-analysis': self.sensitivity,
                        'autoignition-conditions':  cond_list_IDT
                        }
            data_list.append(data)

        return data_list
            
    def run_drgep(self, input_parameters: InputParameters) -> list[str]:

        self.data_list = self.get_data_IDT(input_parameters)

        path = "outputs/reduced_mechanisms/meta/"
        today = date.today().strftime("%Y-%m-%d")
        ID = retrieve_next_ID()

        list_mechanisms = []
        error_limits = []

        # The data dicts only differ by their error limit: write one meta file per
        # limit, then run a single DRGEP reduction that shares the simulations.
        for data in self.data_list:
            inputs = pymars.parse_inputs(data)
            self.model_file = inputs.model
            self.psr_conditions = inputs.psr_conditions
            self.flame_conditions = inputs.plflame_conditions
            self.ignition_conditions = inputs.ignition_conditions
            self.upper_threshold=inputs.upper_threshold
            self.target_species=inputs.target_species
            self.safe_species=inputs.safe_species
            self.error_limit = inputs.error

            data_pickle = {
                "model_file": self.model_file,
                "psr_conditions": self.psr_conditions,
                "flame_conditions": self.flame_conditions,
                "ignition_conditions": self.ignition_conditions,
                "upper_threshold": self.upper_threshold,
                "target_species": self.target_species,
                "safe_species": self.safe_species,
                "error_limit": self.error_limit,
            }

            name_mechanism = today + f"-{ID}-" + input_parameters.mechanism + f"-error{self.error_limit}"
            list_mechanisms.append(name_mechanism)
            error_limits.append(self.error_limit)

            with open(path + name_mechanism + "-meta.pkl", "wb") as f:
                pickle.dump(data_pickle, f)

        drgep.run_drgep_multi(self.model_file, self.ignition_conditions, self.psr_conditions, self.flame_conditions,
                              error_limits, self.target_species, self.safe_species, threshold_upper=None,
                              num_threads=self.num_threads, path='temp/', id=ID)

        return list_mechanisms

def create_fuel_sweep(fuel: list[FuelComponent]) -> list[dict[str, float]]:
    if len(fuel) != 2:
        return [
            {
                component.species: component.fraction
                for component in fuel
                if component.fraction != 0
            }
        ]

    component_1, component_2 = fuel

    sweep = [
        (1.00, 0.00),
        (0.75, 0.25),
        (0.50, 0.50),
        (0.25, 0.75),
        (0.00, 1.00),
    ]

    user_fraction = (component_1.fraction, component_2.fraction)

    if not any(np.allclose(user_fraction, point) for point in sweep):
        sweep.append(user_fraction)

    return [
        {
            species: fraction
            for species, fraction in [
                (component_1.species, fraction_1),
                (component_2.species, fraction_2),
            ]
            if fraction != 0 # show species only if fraction different from 0
        }
        for fraction_1, fraction_2 in sweep
    ]
