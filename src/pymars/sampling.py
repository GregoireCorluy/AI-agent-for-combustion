"""Module for sampling thermochemical data and global metrics"""
import os
import multiprocessing
import logging
import hashlib
import json
from typing import NamedTuple, Dict

import numpy as np
import yaml
import cantera as ct

#from .simulation import Simulation, Simulation_PSR, Simulation_PLFlame

from .simulation import Simulation, Simulation_PSR, Simulation_PLFlame



data_files = {
    'data_ignition': 'temp/ignition_data.dat', 'output_ignition': 'temp/ignition_output.txt',
    'data_psr': 'psr_data.dat', 'output_psr': 'psr_output.txt',
    'data_plflame': 'plflame_data.dat', 'output_plflame': 'plflame_output.txt'
    }


def _ignition_cache_path(model, conditions, phase_name, path, purpose):
    """Return a cache directory unique to the mechanism and ignition inputs."""
    digest = hashlib.sha256()
    model_path = os.path.abspath(model)
    try:
        with open(model_path, 'rb') as model_file:
            for block in iter(lambda: model_file.read(1024 * 1024), b''):
                digest.update(block)
    except OSError:
        # Preserve a deterministic cache key for Cantera model identifiers that
        # are not filesystem paths.
        digest.update(os.fspath(model).encode('utf-8'))
    payload = {
        'phase': phase_name,
        'purpose': purpose,
        'conditions': [case._asdict() for case in conditions],
    }
    digest.update(json.dumps(payload, sort_keys=True, default=str).encode('utf-8'))
    cache_path = os.path.join(path or '.', 'simulation_cache', digest.hexdigest())
    os.makedirs(cache_path, exist_ok=True)
    return cache_path

class InputIgnition(NamedTuple):

    """Holds input parameters for a single autoignition case.
    """
    kind: str
    temperature: float
    pressure: float

    end_time: float = 0.0
    max_steps: int = 10000

    equivalence_ratio: float = 0.0
    fuel: Dict = {}
    oxidizer: Dict = {}
    reactants: Dict = {}
    composition_type: str = 'mole'



class InputPSR(NamedTuple):
    

    """Holds input parameters for single PSR simulation.
    """
    temperature: float
    pressure: float

    end_time: float 
    residence_time: float 
    #max_steps: int = 10000

    equivalence_ratio: float = 0.0
    fuel: Dict = {}
    oxidizer: Dict = {}
    reactants: Dict = {}
    composition_type: str = 'mole'
    target_species_PSR: set = {} 



class InputPLFlame(NamedTuple):
    """Holds input parameters for single premixed laminar flame simulation.
    """
    #kind: str
    temperature: float
    pressure: float

    #end_time: float = 0.0
    

    equivalence_ratio: float = 0.0
    fuel: Dict = {}
    oxidizer: Dict = {}
    reactants: Dict = {}
    

    composition_type: str = 'mole'
    max_steps: int = 10000


def simulation_worker(sim_tuple):
    """Worker for multiprocessing of simulation cases.

    Parameters
    ----------
    sim_tuple : tuple
        Contains Simulation object and other parameters needed to setup
        and run case.

    Returns
    -------
    sim : Simulation
        Object with simulation metadata

    """
    sim, stop_at_ignition = sim_tuple

    if not os.path.isfile(os.path.join(sim.path, str(sim.idx) + '.h5')):
        sim.setup_case()
        sim.run_case(stop_at_ignition)

    sim = Simulation(sim.idx, sim.properties, sim.model, phase_name=sim.phase_name, path=sim.path)
    return sim

def simulation_worker_plflame(sim_tuple):
    """Worker for multiprocessing of simulation cases.
  
    Parameters
    ----------
    sim_tuple : tuple
        Contains Simulation object and other parameters needed to setup
        and run case.

    Returns
    -------
    sim : Simulation
        Object with simulation metadata

    """
    sim = sim_tuple


    sim.setup_case()
    sim.run_case()



    sim = Simulation_PLFlame(sim.idx, sim.properties, sim.model, phase_name=sim.phase_name, path=sim.path)

    return sim

def simulation_worker_psr(sim_tuple):
    """Worker for multiprocessing of simulation cases.
  
    Parameters
    ----------
    sim_tuple : tuple
        Contains Simulation object and other parameters needed to setup
        and run case.

    Returns
    -------
    sim : Simulation
        Object with simulation metadata

    """
    sim = sim_tuple


    sim.setup_case()
    sim.run_case()



    sim = Simulation_PSR(sim.idx, sim.properties, sim.model, phase_name=sim.phase_name, path=sim.path)

    return sim



def ignition_worker(sim_tuple):
    """ Worker for multiprocessing of ignition delay only cases.

    Parameters
    ----------
    sim_tuple : tuple
        Tuple of Simulation object to be run and identifier

    Returns
    -------
    dict
        Case identifier and calculated ignition delay

    """

    sim, idx = sim_tuple
    cache_file = os.path.join(sim.path, str(sim.idx) + '.h5')
    if not os.path.isfile(cache_file):
        sim.setup_case()
        sim.run_case()
    ignition_delay = sim.process_results(skip_data=True)
    return {idx: ignition_delay}


def psr_worker(sim_tuple):
    """ Worker for multiprocessing of ignition delay only cases.

    Parameters
    ----------
    sim_tuple : tuple
        Tuple of Simulation object to be run and identifier

    Returns
    -------
    dict
        Case identifier and calculated ignition delay

    """

    sim, idx = sim_tuple
    sim.setup_case()
    psr_X = sim.calculate_psr()
    
    #print('sim psr worker:     ', type(sim), vars(sim))

    #print('sim psr worker:     ', sim.gas.X)




    return {idx: psr_X}



def plflame_worker(sim_tuple):
    """ Worker for multiprocessing of ignition delay only cases.

    Parameters
    ----------
    sim_tuple : tuple
        Tuple of Simulation object to be run and identifier

    Returns
    -------
    dict
        Case identifier and calculated ignition delay

    """

    sim, idx = sim_tuple
    sim.setup_case()
    plflame_lbv = sim.calculate_plflame()
    
    #print('sim psr worker:     ', type(sim), vars(sim))

    #print('sim psr worker:     ', sim.gas.X)




    return {idx: plflame_lbv}




def calculate_error(metrics_original, metrics_test):
    

    """

    Calculates error of global metrics between test and original model.

    Parameters
    ----------
    metrics_original : numpy.ndarray
        Metrics serving as basis of error calculation
    metrics_test : numpy.ndarray
        Metrics for which error is being calculated with respect to ``metrics_original``

    Returns
    -------
    error : float
        Maximum error over all metrics
    
    """

    metrics_original = np.asarray(metrics_original, dtype=float)
    metrics_test = np.asarray(metrics_test, dtype=float)
    if metrics_original.shape != metrics_test.shape:
        raise ValueError(
            'Original and test ignition-delay arrays must have matching shapes.'
        )

    valid = (
        np.isfinite(metrics_original)
        & np.isfinite(metrics_test)
        & (metrics_original > 0.0)
        & (metrics_test > 0.0)
    )
    excluded = int(valid.size - np.count_nonzero(valid))
    if excluded:
        logging.warning(
            'Excluding %d no-ignition or invalid case(s) from IDT error calculation.',
            excluded,
        )
    if not np.any(valid):
        logging.warning('No paired ignition delays are available for IDT error calculation.')
        return 100.0

    return 100 * np.max(
        np.abs(metrics_original[valid] - metrics_test[valid]) / metrics_original[valid]
    )

def calculate_error_psr(metrics_original, metrics_test):
    

    """

    Calculates error of global metrics between test and original model.

    Parameters
    ----------
    metrics_original : numpy.ndarray
        Metrics serving as basis of error calculation
    metrics_test : numpy.ndarray
        Metrics for which error is being calculated with respect to ``metrics_original``


    Returns
    -------
    error : float
        Maximum error over all metrics
    
    """

    #print('metrics_original:   ', metrics_original)

    #print('metrics_test:   ', metrics_test)
    #print('metrics_originallllll       ',metrics_original)
    #print('metrics_originallllll[0]       ',metrics_original[0])

    N_species = len(metrics_original[0])
    error_vec = np.zeros(len(metrics_original))
    #print('metrics:     ', metrics_original, metrics_test)
    for i in range(len(error_vec)):
         #print('metrics: ', np.abs(metrics_original[i] - metrics_test[i])/metrics_original[i] *100 )
         error_vec[i] = np.max( ( np.abs(metrics_original[i] - metrics_test[i])/metrics_original[i] ) ) #max entre todas as especies

    #print('error_vec: ', error_vec*100)
    error = 100 *  np.max(   error_vec ) 

    #print(error_vec, error)
    # if any zero ignition delays, set error to 100
    #if any(metrics_test == 0.0):
    #    error = 100.0

    return error



def calculate_error_plflame(metrics_original, metrics_test):
    

    """

    Calculates error of global metrics between test and original model.

    Parameters
    ----------
    metrics_original : numpy.ndarray
        Metrics serving as basis of error calculation
    metrics_test : numpy.ndarray
        Metrics for which error is being calculated with respect to ``metrics_original``


    Returns
    -------
    error : float
        Maximum error over all metrics
    
    """

    #print('mtc or:      ', metrics_original)
    #print('mtc tst:      ', metrics_test)

    error = 100 * np.max(np.abs(metrics_original - metrics_test) / metrics_original)
    # if any zero ignition delays, set error to 100
    if any(metrics_test == 0.0):
        error = 100.0

    return error


def read_metrics(ignition_conditions, psr_conditions=[], flame_conditions=[]):
    """ 
    Reads in stored already-sampled metrics.

    Parameters
    ----------
    ignition_conditions : list of InputIgnition
        List of autoignition initial conditions.
    psr_conditions : list of InputPSR, optional
        List of PSR simulation conditions.
    flame_conditions : list of InputLaminarFlame, optional
        List of laminar flame simulation conditions.

    Returns
    -------
    ignition_delays : numpy.ndarray
        Calculated metrics for model, used for evaluating error

    """
    if ignition_conditions:
        exists_output = os.path.isfile(data_files['output_ignition'])
        if exists_output:
            ignition_delays = np.genfromtxt(data_files['output_ignition'], delimiter=',')
        else:
            raise SystemError('Error, no ignition output file present.')

    if psr_conditions:
        raise NotImplementedError('PSR calculations not currently supported.')
    
    if flame_conditions:
        raise NotImplementedError('Laminar flame calculations not currently supported.')

    return ignition_delays



 


def sample_metrics(model, ignition_conditions=[], psr_conditions=[], plflame_conditions=[],
                   phase_name='', num_threads=1, path='', reuse_saved=False
                   ):

    
    """Evaluates metrics used for determining error of reduced model

    Initially, supports autoignition delay only.

    Parameters
    ----------
    model : str
        Filename for Cantera model for performing simulations
    ignition_conditions : list of InputIgnition
        List of autoignition initial conditions.
    psr_conditions : list of InputPSR, optional
        List of PSR simulation conditions.
    flame_conditions : list of InputLaminarFlame, optional
        List of laminar flame simulation conditions.
    phase_name : str, optional
        Optional name for phase to load from CTI file (e.g., 'gas'). 
    num_threads : int, optional
        Number of CPU threads to use for performing simulations in parallel.
        Optional; default = 1, in which the multiprocessing module is not used.
        If 0, then use the available number of cores minus one. Otherwise,
        use the specified number of threads.
    path : str, optional
        Optional path for writing files
    reuse_saved : bool, optional
        Flag to reuse saved output
    
    Returns
    -------
    ignition_delays : numpy.ndarray
        Calculated metrics for model, used for evaluating error

    """
    # If number of threads specified as 0, use either max number of available
    # cores minus 1, or use 1 if multiple cores not available.
    if not num_threads:
        num_threads = multiprocessing.cpu_count()-1 or 1

    
    ignition_delays = np.zeros(len(ignition_conditions))
    X_psr_aux=[]
    plflame_lbv_aux = [] 


# ==========================================================================
#  ___ ____ _____ 
# |_ _|  _ \_   _|
#  | || | | || |  
#  | || |_| || |  
# |___|____/ |_|  


    if ignition_conditions:
        cache_path = _ignition_cache_path(
            model, ignition_conditions, phase_name, path, purpose='idt'
        )
        
        simulations = []
        for idx, case in enumerate(ignition_conditions):
            simulations.append([
                Simulation(idx, case, model, phase_name=phase_name, path=cache_path), idx
                ])

        jobs = tuple(simulations)
        if num_threads == 1:
            results = [ignition_worker(job) for job in jobs]
        else:
            with multiprocessing.Pool(processes=num_threads) as pool:
                results = pool.map(ignition_worker, jobs)

        results = {key: val for result in results for key, val in result.items()}
        ignition_delays = np.zeros(len(results))
        for idx, ignition_delay in results.items():
            ignition_delays[idx] = ignition_delay if ignition_delay > 0.0 else np.nan
            
            
        #return ignition_delays

# ==========================================================================
#  ____  ____  ____  
# |  _ \/ ___||  _ \ 
# | |_) \___ \| |_) |
# |  __/ ___) |  _ < 
# |_|   |____/|_| \_\
 
        
    if psr_conditions:
            
            #exists_output = os.path.isfile(data_files['output_psr'])
            #if reuse_saved and exists_output:
            #    X_psr_aux = np.genfromtxt(data_files['output_psr'], delimiter=',')
                
            
            #if reuse_saved and len(ignition_delays) == len(ignition_conditions):
             #   logging.info('Reusing existing psr samples for the starting model.')
            #else:
                simulations = []
                X_psr_aux=[]
                for idx, case in enumerate(psr_conditions):
                    simulations.append([
                        Simulation_PSR(idx, case, model, phase_name=phase_name, path=path), idx])
    
                jobs = tuple(simulations)
                if num_threads == 1:
                    results = []
                    for job in jobs:
                        results.append(psr_worker(job))
                else:
                    pool = multiprocessing.Pool(processes=num_threads)
                    results = pool.map(psr_worker, jobs)
                    pool.close()
                    pool.join()
    
                results = {key:val for k in results for key, val in k.items()}
                #ignition_delays = np.zeros(len(results))
                for idx, psr_data_aux in results.items():
                    X_psr_aux.append(psr_data_aux)
                
                X_psr_aux = np.array(X_psr_aux)
            #return X_psr_aux   
 

# ==========================================================================
  
    
    if plflame_conditions:

            #exists_output = os.path.isfile(data_files['output_psr'])
            #if reuse_saved and exists_output:
            #    X_psr_aux = np.genfromtxt(data_files['output_psr'], delimiter=',')
                
            
            #if reuse_saved and len(ignition_delays) == len(ignition_conditions):
             #   logging.info('Reusing existing psr samples for the starting model.')
            #else:
                simulations = []
                plflame_lbv_aux=[]
                for idx, case in enumerate(plflame_conditions):
                    simulations.append([
                        Simulation_PLFlame(idx, case, model, phase_name=phase_name, path=path), idx])
    
                jobs = tuple(simulations)
                if num_threads == 1:
                    results = []
                    for job in jobs:
                        results.append(plflame_worker(job))
                else:
                    pool = multiprocessing.Pool(processes=num_threads)
                    results = pool.map(plflame_worker, jobs)
                    pool.close()
                    pool.join()
    
                results = {key:val for k in results for key, val in k.items()}
                #ignition_delays = np.zeros(len(results))
                for idx, plflame_data_aux in results.items():
                    plflame_lbv_aux.append(plflame_data_aux)
                
                plflame_lbv_aux = np.array(plflame_lbv_aux)
            #return X_psr_aux   
        

    return ignition_delays, X_psr_aux, plflame_lbv_aux



def parse_ignition_inputs(model, conditions, phase_name=''):
    """Parses input for autoignition simulations, raising an error on any errors.

    Parameters
    ----------
    model : str
        Name of Cantera-format kinetic model
    conditions : dict
        Dictionary with list of autoignition inputs
    phase_name : str, optional
        Optional name for phase to load from CTI file (e.g., 'gas'). 
    
    Returns
    -------
    list of InputIgnition
        List of validated objects with autoignition input parameters

    """
    gas = ct.Solution(model, phase_name)
    
    inputs = []
    for idx, case in enumerate(conditions):
        pre = f'Ignition input {idx}: '
        
        # check required keys        
        kind = case.get('kind', '')
        temperature = case.get('temperature', 0.0)
        pressure = case.get('pressure', 0.0)

        assert kind in ['constant volume', 'constant pressure'], (
            pre + '"case" needs to be "constant volume" or "constant pressure'
            )
        assert temperature > 0.0, pre + '"temperature" needs to be > 0'
        assert pressure > 0.0, pre + '"pressure" needs to be a number > 0'

        end_time = case.get('end-time', 0)
        max_steps = case.get('max-steps', 10000)
        
        equiv_ratio = case.get('equivalence-ratio', 0.0)
        fuel = case.get('fuel', [])
        oxidizer = case.get('oxidizer', [])

        reactants = case.get('reactants', [])

        assert (bool(equiv_ratio or fuel or oxidizer) + bool(reactants)) == 1, (
            pre + 'should specify either equivalence-ratio/fuel/oxidizer or reactants.'
            )
        
        if equiv_ratio or fuel or oxidizer:
            assert equiv_ratio > 0.0, pre + 'needs non-zero "equivalence-ratio"'

            assert fuel, pre + 'needs "fuel" with at least one entry'
            for entry in fuel:
                assert fuel[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'fuel species not in model: ' + entry
                    )
            
            assert oxidizer, pre + 'needs "oxidizer" with at least one entry'
            for entry in oxidizer:
                assert oxidizer[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'oxidizer species not in model: ' + entry
                    )
        
        if reactants:
            for entry in reactants:
                assert reactants[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'reactant not in model: ' + entry
                    )
        
        composition_type = case.get('composition-type', 'mole')
        assert composition_type in ['mole', 'mass'], pre + 'composition-type must be "mole" or "mass"'
        assert not (composition_type == 'mass' and equiv_ratio), (
            pre + 'composition-type: must be mole when specifying equivalence ratio'
            )
        
        inputs.append(InputIgnition(
            kind, temperature, pressure, end_time, max_steps,
            equiv_ratio, fuel, oxidizer, reactants, composition_type
        ))

    return inputs




def parse_psr_inputs(model, conditions, phase_name=''):

    """Parses input for PSR simulations, raising an error on any errors.

    Parameters
    ----------
    model : str
        Name of Cantera-format kinetic model
    conditions : dict
        Dictionary with list of PSR inputs
    phase_name : str, optional
        Optional name for phase to load from CTI file (e.g., 'gas'). 
    
    Returns
    -------
    list of InputPSR
        List of validated objects with PSR input parameters


    
    """

    gas = ct.Solution(model, phase_name)
    
    inputs = []
    for idx, case in enumerate(conditions):
        pre = f'psr input {idx}: '
        
        # check required keys        
        #kind = case.get('kind', '')
        temperature = case.get('temperature', 0.0)
        pressure = case.get('pressure', 0.0)
        species_PSR = case.get('target_species_PSR', [])
        #assert kind in ['constant volume', 'constant pressure'], (
        #    pre + '"case" needs to be "constant volume" or "constant pressure'
        #    )
        assert temperature > 0.0, pre + '"temperature" needs to be > 0'
        assert pressure > 0.0, pre + '"pressure" needs to be a number > 0'

        end_time = case.get('end-time', 60)
        #max_steps = case.get('max-steps', 10000)
        residence_time = case.get('residence_time', 1)
        equiv_ratio = case.get('equivalence-ratio', 0.0)
        fuel = case.get('fuel', [])
        oxidizer = case.get('oxidizer', [])

        reactants = case.get('reactants', [])

        assert (bool(equiv_ratio or fuel or oxidizer) + bool(reactants)) == 1, (
            pre + 'should specify either equivalence-ratio/fuel/oxidizer or reactants.'
            )
        
        if equiv_ratio or fuel or oxidizer:
            assert equiv_ratio > 0.0, pre + 'needs non-zero "equivalence-ratio"'

            assert fuel, pre + 'needs "fuel" with at least one entry'
            for entry in fuel:
                assert fuel[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'fuel species not in model: ' + entry
                    )
            
            assert oxidizer, pre + 'needs "oxidizer" with at least one entry'
            for entry in oxidizer:
                assert oxidizer[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'oxidizer species not in model: ' + entry
                    )
        
        if reactants:
            for entry in reactants:
                assert reactants[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'reactant not in model: ' + entry
                    )
        
        composition_type = case.get('composition-type', 'mole')
        assert composition_type in ['mole', 'mass'], pre + 'composition-type must be "mole" or "mass"'
        assert not (composition_type == 'mass' and equiv_ratio), (
            pre + 'composition-type: must be mole when specifying equivalence ratio'
            )
        
        inputs.append(InputPSR(
            temperature, pressure, end_time, residence_time, 
            equiv_ratio, fuel, oxidizer, reactants, composition_type, species_PSR
        ))
    
    return inputs





def parse_plflame_inputs(model, conditions, phase_name=''):
    """Parses input for premixed laminar flame simulations, raising an error on any errors.

    Parameters
    ----------
    model : str
        Name of Cantera-format kinetic model
    conditions : dict
        Dictionary with list of laminar flame inputs
    phase_name : str, optional
        Optional name for phase to load from CTI file (e.g., 'gas'). 
    
    Returns
    -------
    list of InputLaminarFlame
        List of validated objects with laminar flame input parameters

    """
    gas = ct.Solution(model, phase_name)
    
    inputs = []
    for idx, case in enumerate(conditions):
        pre = f'plflame input {idx}: '
        
        # check required keys        
        #kind = case.get('kind', '')
        temperature = case.get('temperature', 0.0)
        pressure = case.get('pressure', 0.0)
        #species_PSR = case.get('target_species_PSR', [])
        #assert kind in ['constant volume', 'constant pressure'], (
        #    pre + '"case" needs to be "constant volume" or "constant pressure'
        #    )
        assert temperature > 0.0, pre + '"temperature" needs to be > 0'
        assert pressure > 0.0, pre + '"pressure" needs to be a number > 0'

        #end_time = case.get('end-time', 60)
        max_steps = case.get('max-steps', 10000)
        #residence_time = case.get('residence_time', 1)
        equiv_ratio = case.get('equivalence-ratio', 0.0)
        #print('equiv_ratiooooooooo:     ', equiv_ratio)
        fuel = case.get('fuel', [])
        oxidizer = case.get('oxidizer', [])

        reactants = case.get('reactants', [])

        assert (bool(equiv_ratio or fuel or oxidizer) + bool(reactants)) == 1, (
            pre + 'should specify either equivalence-ratio/fuel/oxidizer or reactants.'
            )
        
        if equiv_ratio or fuel or oxidizer:
            assert equiv_ratio > 0.0, pre + 'needs non-zero "equivalence-ratio"'

            assert fuel, pre + 'needs "fuel" with at least one entry'
            for entry in fuel:
                assert fuel[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'fuel species not in model: ' + entry
                    )
            
            assert oxidizer, pre + 'needs "oxidizer" with at least one entry'
            for entry in oxidizer:
                assert oxidizer[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'oxidizer species not in model: ' + entry
                    )
        
        if reactants:
            for entry in reactants:
                assert reactants[entry] > 0, pre + entry + ' value needs to be a number > 0'
                assert entry in gas.species_names, (
                    pre + 'reactant not in model: ' + entry
                    )
        
        composition_type = case.get('composition-type', 'mole')
        assert composition_type in ['mole', 'mass'], pre + 'composition-type must be "mole" or "mass"'
        assert not (composition_type == 'mass' and equiv_ratio), (
            pre + 'composition-type: must be mole when specifying equivalence ratio'
            )
        
        inputs.append(InputPLFlame(
            temperature, pressure,  
            equiv_ratio, fuel, oxidizer, reactants, composition_type
        ))
    
    return inputs


def sample(model, ignition_conditions=[], psr_conditions=[], plflame_conditions=[], phase_name='', num_threads=1, path=''):

    """Samples thermochemical data and generates metrics for various phenomena.

    Initially, supports autoignition delay only.

    Parameters
    ----------
    model : str
        Filename for Cantera model for performing simulations
    ignition_conditions : list of InputIgnition
        List of autoignition initial conditions.
    psr_conditions : list of InputPSR, optional
        List of PSR simulation conditions.
    flame_conditions : list of InputLaminarFlame, optional
        List of laminar flame simulation conditions.
    phase_name : str, optional
        Optional name for phase to load from CTI file (e.g., 'gas'). 
    num_threads : int
        Number of CPU threads to use for performing simulations in parallel.
        Optional; default = 1, in which the multiprocessing module is not used.
        If 0, then use the available number of cores minus one. Otherwise,
        use the specified number of threads.
    path : str, optional
        Optional path for writing files
    
    Returns
    -------
    tuple
        Ignition metrics, PSR/flame metrics, sampled states, and ignition
        conditions that successfully ignited in the detailed mechanism.

    """
    
    # If number of threads given as 0, use either max number of available
    # cores minus 1, or use 1 if multiple cores not available.

    
    if not num_threads:
        num_threads = multiprocessing.cpu_count()-1 or 1

    ignition_delays = np.zeros(len(ignition_conditions))
    valid_ignition_conditions = []
    ignition_data = []
    psr_X_arr = []
    psr_data = [] 
    plflame_lbv = [] 
    plflame_data = [] 
    

    data_conc = []

    # ==========================================================================
    #  ___ ____ _____ 
    # |_ _|  _ \_   _|
    #  | || | | || |  
    #  | || |_| || |  
    # |___|____/ |_|  
  
    if ignition_conditions:
        cache_path = _ignition_cache_path(
            model, ignition_conditions, phase_name, path, purpose='trajectory'
        )
    
        
        # Each worker reuses its matching HDF5 case or runs that case if missing.
        stop_at_ignition = False
        simulations = []
        for idx, case in enumerate(ignition_conditions):
            simulations.append(
                [Simulation(idx, case, model, phase_name=phase_name, path=cache_path), stop_at_ignition
            ])

        jobs = tuple(simulations)
        if num_threads == 1:
            results = []
            for job in jobs:
                results.append(simulation_worker(job))
        else:
            pool = multiprocessing.Pool(processes=num_threads)
            results = pool.map(simulation_worker, jobs)
            pool.close()
            pool.join()
        #print('results:  ', vars(results[0]))
        successful_delays = []
        ignition_data = []
        failed_cases = []
        for idx, sim in enumerate(results):
            ignition_delay, data = sim.process_results()
            if not np.isfinite(ignition_delay) or ignition_delay <= 0.0:
                failed_cases.append((idx, ignition_conditions[idx]))
                continue

            valid_ignition_conditions.append(ignition_conditions[idx])
            successful_delays.append(ignition_delay)
            ignition_data += list(data)
            data_conc += list(data)
            #print(idx, len(results), len(data), len(ignition_data))

        ignition_delays = np.asarray(successful_delays, dtype=float)
        if failed_cases:
            failed_descriptions = [
                f'case {idx} (T={case.temperature:g} K, P={case.pressure:g} atm)'
                for idx, case in failed_cases
            ]
            logging.warning(
                'Excluding detailed-mechanism cases with no ignition from reduction '
                'metrics and sampled states: %s',
                ', '.join(failed_descriptions),
            )

        ignition_data_aux = np.array(ignition_data)



        np.savetxt(data_files['data_ignition'], ignition_data_aux, delimiter=',')
        np.savetxt(data_files['output_ignition'], ignition_delays, delimiter=',')

        #return ignition_delays, ignition_data

    # ==========================================================================
    #  ____  ____  ____  
    # |  _ \/ ___||  _ \ 
    # | |_) \___ \| |_) |
    # |  __/ ___) |  _ < 
    # |_|   |____/|_| \_\
  
            
    if psr_conditions:
     

        # check for presence of data and output files; if present, reuse.
        matches_number = False
        matches_shape = False
        exists_data = os.path.isfile(data_files['data_psr'])
        exists_output = os.path.isfile(data_files['output_psr'])
  
        # 'data_psr': 'psr_data.dat', 'output_psr': 'psr_output.txt',


        if exists_data and exists_output:
            psr = np.genfromtxt(data_files['output_psr'], delimiter=',')
            psr_data = np.genfromtxt(data_files['data_psr'], delimiter=',')
            # need to check that saved data at least matches the number of cases
            matches_number = (
                psr.size == len(psr_conditions) and 
                psr_data.shape[0] / 20 == len(psr_conditions)
                )
            
            # also check that expected data is right shape (e.g., in case number of species 
            # has changed if running a new model)
            gas = ct.Solution(model, phase_name)
            matches_shape = psr_data.shape[1] == 2 + gas.n_species

        if matches_number and matches_shape:
            logging.info('Reusing existing psr samples for the starting model.')
        else:
            logging.info('Running psr simulations for starting model.')
            stop_at_ignition = False
            simulations = []
            for idx, case in enumerate(psr_conditions):
                simulations.append(
                    Simulation_PSR(idx, case, model, phase_name=phase_name, path=path)
                    )

            jobs = tuple(simulations)
            if num_threads == 1:
                results = []
                for job in jobs:
                    results.append(simulation_worker_psr(job))
            else:
                pool = multiprocessing.Pool(processes=num_threads)
                results = pool.map(simulation_worker_psr, jobs)
                pool.close()
                pool.join()

              
            for idx, sim in enumerate(results):
                psr_X_arr_aux, data = sim.process_results()
                #print('process results:   ', psr_X_arr_aux, type(psr_X_arr_aux), data, type(data))
                psr_X_arr += list(psr_X_arr_aux)
                psr_data += list(data)
                data_conc+=list(data)
                sim.clean()
            
            psr_X_arr = np.array(psr_X_arr)
            psr_data_aux = np.array(psr_data)


            np.savetxt(data_files['data_psr'], psr_data_aux, delimiter=',')
            np.savetxt(data_files['output_psr'], psr_X_arr, delimiter=',')

        #return psr_X_arr, psr_data
     
    #ignition_data = np.array(ignition_data)
    #psr_data = np.array(psr_data)


    #print('data ig        :', ignition_data)
    #print('data psr        :', psr_data)

    # ==========================================================================
    #'data_plflame': 'plflame_data.dat', 'output_plflame': 'plflame_output.txt'

    if plflame_conditions:

        #print('entrou plflame conditionns')

        # check for presence of data and output files; if present, reuse.
        matches_number = False
        matches_shape = False
        exists_data = os.path.isfile(data_files['data_plflame'])
        exists_output = os.path.isfile(data_files['output_plflame'])
  
        # 'data_psr': 'psr_data.dat', 'output_psr': 'psr_output.txt',


        if exists_data and exists_output:
            plflame = np.genfromtxt(data_files['output_plflame'], delimiter=',')
            plflame_data = np.genfromtxt(data_files['data_plflame'], delimiter=',')
            # need to check that saved data at least matches the number of cases
            matches_number = (
                plflame.size == len(plflame_conditions) and 
                plflame_data.shape[0] / 20 == len(plflame_conditions)
                )
            
            # also check that expected data is right shape (e.g., in case number of species 
            # has changed if running a new model)
            gas = ct.Solution(model, phase_name)
            matches_shape = plflame_data.shape[1] == 2 + gas.n_species

        if matches_number and matches_shape:
            logging.info('Reusing existing plflame samples for the starting model.')
        else:
            logging.info('Running plflame simulations for starting model.')
            #stop_at_ignition = False
            simulations = []
            for idx, case in enumerate(plflame_conditions):
                simulations.append(
                    Simulation_PLFlame(idx, case, model, phase_name=phase_name, path=path)
                    )

            jobs = tuple(simulations)
            if num_threads == 1:
                results = []
                for job in jobs:
                    results.append(simulation_worker_plflame(job))
            else:
                pool = multiprocessing.Pool(processes=num_threads)
                results = pool.map(simulation_worker_plflame, jobs)
                pool.close()
                pool.join()


              
            for idx, sim in enumerate(results):
                plflame_lbv_aux, data = sim.process_results()
                #print('plflame_lbv_aux      ', plflame_lbv_aux)
                #print('process results:   ', psr_X_arr_aux, type(psr_X_arr_aux), data, type(data))
                plflame_lbv.append(plflame_lbv_aux)
                plflame_data += list(data)
                data_conc+=list(data)
                sim.clean()
            
            plflame_lbv = np.array(plflame_lbv)
            plflame_data_aux = np.array(plflame_data)


            np.savetxt(data_files['data_plflame'], plflame_data_aux, delimiter=',')
            np.savetxt(data_files['output_plflame'], plflame_lbv, delimiter=',')



    data_conc = np.array(data_conc)

    #print('plflame_lbv inside sample:      ', plflame_lbv)
    
    #print('data conc        :', data_conc)
    if ignition_conditions and not valid_ignition_conditions and data_conc.size == 0:
        raise ValueError(
            'No detailed-mechanism ignition cases succeeded and no other '
            'sampled states are available to build reduction matrices.'
        )

    return (ignition_delays, psr_X_arr, plflame_lbv, data_conc,
            valid_ignition_conditions)
          
