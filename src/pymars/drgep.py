"""Module containing Directed Relation Graph with Error Propagation (DRGEP) reduction method.
"""
import os
import re
import tempfile
from datetime import date
import logging
from collections import deque
from heapq import heappush, heappop
from itertools import count
import psutil
import pickle

import numpy as np
import networkx
import cantera as ct

#from . import soln2cti
#from .sampling import sample, sample_metrics, calculate_error
#from .reduce_model import trim, ReducedModel


from .sampling import sample, sample_metrics, calculate_error, calculate_error_psr, calculate_error_plflame
from .reduce_model import trim, ReducedModel, reduced_model_path


def mod_dijkstra(G, source, get_weight, pred=None, paths=None, 
                 cutoff=None, target=None
                 ):
    """Modified implementation of Dijkstra's algorithm for DRGEP method.
    
    Multiples values along graph pathways instead of adding and returns a dictionary 
    with nodes as keys and values containing the greatest path to that node. 
    Each edge weight must be <= 1 so that the further they are from the source, 
    the less important they are.

    Parameters
    ----------
    G : networkx.Graph
        Graph to be considered
    source : str or int
       Starting node for path
    get_weight: function
        Function for getting edge weight
    pred: list, optional
        List of predecessors of a node
    paths: dict, optional
        Path from the source to a target node.
    target : str or int, optional
       Ending node for path
    cutoff : int or float, optional
       Depth to stop the search. Only paths of length <= cutoff are returned.

    Returns
    -------
    distance, path : dict
       Returns a tuple of two dictionaries keyed by node.
       The first dictionary stores distance from the source.
       The second stores the path from the source to that node.
    pred, distance : dict
       Returns two dictionaries representing a list of predecessors
       of a node and the distance to each node.
    distance : dict
       Dictionary of greatest lengths keyed by target.

    """
    G_succ = G.succ if G.is_directed() else G.adj #Adjaceny list
    push = heappush
    pop = heappop
    dist = {}  # dictionary of final distances
    seen = {source: 0}
    c = count()
    fringe = []  # use heapq with (distance,label) tuples
    push(fringe, (0, next(c), source))
    while fringe:
        cont = 0
        (d, _, v) = pop(fringe)
        if v in dist and d < dist[v]:
            continue  # already searched this node.
        if v == source:
            d = 1
        dist[v] = d 
        if v == target:
            break
        for u, e in G_succ[v].items(): #For all adjancent edges, get weights and multiply them by current path taken. 
            cost = get_weight(v, u, e)
            if cost is None:
                continue
            vu_dist = dist[v] * get_weight(v, u, e)
            if cutoff is not None:
                if vu_dist < cutoff:
                    continue
            #if v in dist:
                #if vu_dist > dist[v]:
                    #raise ValueError('Contradictory paths found:',
                                    #'weights greater than one?')
            elif u not in seen or vu_dist > seen[u]: #If this path to u is greater than any other path we've seen, push it to the heap to be added to dist.
                seen[u] = vu_dist
                push(fringe, (vu_dist, next(c), u))
                if paths is not None:
                    paths[u] = paths[v] + [u]
                if pred is not None:
                    pred[u] = [v]
            elif vu_dist == seen[u]:
                if pred is not None:
                    pred[u].append(v)

    if paths is not None:
        return (dist, paths)
    if pred is not None:
        return (pred, dist)
    return dist


def ss_dijkstra_path_length_modified(G, source, cutoff=None, weight='weight'):
    """Compute the greatest path length via multiplication between source and all other
    reachable nodes for a weighted graph with all weights <= 1.

    Parameters
    ----------
    G : networkx.Graph
        Graph to be considered
    source : node label
       Starting node for path
    weight: str, optional (default='weight')
       Edge data key corresponding to the edge weight.
    cutoff : int or float, optional
       Depth to stop the search. Only paths of length <= cutoff are returned.

    Returns
    -------
    length : dictionary
       Dictionary of shortest lengths keyed by target.

    Examples
    --------
    >>> G=networkx.path_graph(5)
    >>> length=networkx.ss_dijkstra_path_length_modified(G,0)
    >>> length[4]
    1
    >>> print(length)
    {0: 0, 1: 1, 2: 1, 3: 1, 4: 1}

    Notes
    -----
    Edge weight attributes must be numerical and <= 1.
    Distances are calculated as products of weighted edges traversed.
    Don't use a cutoff.

    See Also
    --------
    single_source_dijkstra()

    """
    if G.is_multigraph():
        get_weight = lambda u, v, data: min(
            eattr.get(weight, 1) for eattr in data.values())
    else:
        get_weight = lambda u, v, data: data.get(weight, 1)

    return mod_dijkstra(G, source, get_weight, cutoff=cutoff)


def create_drgep_matrix(state, solution):
    """Creates DRGEP graph adjacency matrix

    Parameters
    ----------
    state : tuple
        Tuple of state with temperature, pressure, and species mass fractions
    solution : cantera.Solution
        Cantera object of the solution being analyzed

    Returns
    -------
    adjacency_matrix : numpy.ndarray
        Adjacency matrix based on calculated direct interaction coefficients

    """
    temp, pressure, mass_fractions = state
    solution.TPY = temp, pressure, mass_fractions

    net_stoich = solution.product_stoich_coeffs - solution.reactant_stoich_coeffs
    flags = np.where(((solution.product_stoich_coeffs != 0) |
                        (solution.reactant_stoich_coeffs !=0 )
                        ), 1, 0)

    # only consider contributions from reactions with nonzero net rates of progress
    valid_reactions = np.where(solution.net_rates_of_progress != 0)[0]
    if valid_reactions.size:
        base_rates = (
            net_stoich[:, valid_reactions] *
            solution.net_rates_of_progress[valid_reactions]
            )
        
        denominator_dest = np.sum(np.maximum(0.0, -base_rates), axis=1)
        denominator_prod = np.sum(np.maximum(0.0, base_rates), axis=1)
        denominator = np.maximum(denominator_prod, denominator_dest)[:, np.newaxis]

        numerator = np.zeros((solution.n_species, solution.n_species))
        for sp_b in range(solution.n_species):
            numerator[:, sp_b] += np.sum(
                base_rates[:, np.where(flags[sp_b, valid_reactions])[0]], axis=1
                )
        numerator = np.abs(numerator)

        # May get divide by zero if an inert species is present, and denominator
        # entry is zero.
        with np.errstate(divide='ignore', invalid='ignore'):
            adjacency_matrix = np.where(denominator != 0, numerator / denominator, 0)

    else:
        adjacency_matrix = np.zeros((solution.n_species, solution.n_species))

    # set diagonals to zero, to avoid self-directing graph edges
    np.fill_diagonal(adjacency_matrix, 0.0)

    return adjacency_matrix


def graph_search_drgep(graph, target_species):
    """Searches graph to generate a dictionary of the greatest paths to all species from one of the targets.

    Parameters
    ----------
    graph : networkx.DiGraph
        Graph representing model
    target_species : list of str
        List of target species to search from

    Returns
    -------
    overall_coefficients : dict
        Overall interaction coefficients; maximum over all paths from all targets to each species

    """
    overall_coefficients = {}
    for target in target_species:
        coefficients = ss_dijkstra_path_length_modified(graph, target)
        # ensure target has importance of 1.0
        coefficients[target] = 1.0

        for sp in coefficients:
            overall_coefficients[sp] = max(overall_coefficients.get(sp, 0.0), coefficients[sp])
    
    return overall_coefficients


def get_importance_coeffs(species_names, target_species, matrices):
    """Calculate importance coefficients for all species

    Parameters
    ----------
    species_names : list of str
        Species names
    target_species : list of str
        List of target species
    matrices : list of numpy.ndarray
        List of adjacency matrices

    Returns
    -------
    importance_coefficients : dict
        Maximum coefficients over all sampled states

    """
    importance_coefficients = {sp:0.0 for sp in species_names}
    name_mapping = {i: sp for i, sp in enumerate(species_names)}
    for matrix in matrices:
        graph = networkx.DiGraph(matrix)
        networkx.relabel_nodes(graph, name_mapping, copy=False)
        coefficients = graph_search_drgep(graph, target_species)
        
        importance_coefficients = {
            sp:max(coefficients.get(sp, 0.0), importance_coefficients[sp]) 
            for sp in importance_coefficients
        }
    
    return importance_coefficients


def reduce_drgep(model_file, species_safe, threshold, importance_coeffs, ignition_conditions, psr_conditions, plflame_conditions,
                 sampled_metrics_idt, sampled_metrics_psr, sampled_metrics_plflame, phase_name='', previous_model=None, num_threads=1, path='', id='', error_limit=None
                 ):

    #print('safe:', species_safe)
    """Given a threshold and DRGEP coefficients, reduce the model and determine the error.

    Parameters
    ----------
    model_file : str
        Filename for model being reduced
    species_safe : list of str
        List of species to always be retained
    threshold : float
        DRG threshold for trimming graph
    importance_coeffs : dict
        Dictionary with species and their overall interaction coefficients.
    ignition_conditions : list of InputIgnition
        List of autoignition initial conditions.
    sampled_metrics: numpy.ndarray
        Global metrics from original model used to evaluate error
    phase_name : str, optional
        Optional name for phase to load from CTI file (e.g., 'gas'). 
    previous_model : ReducedModel, optional
        Model produced at previous threshold level; used to avoid repeated work.
    num_threads : int, optional
        Number of CPU threads to use for performing simulations in parallel.
        Optional; default = 1, in which the multiprocessing module is not used.
        If 0, then use the available number of cores minus one. Otherwise,
        use the specified number of threads.
    path : str, optional
        Optional path for writing files

    Returns
    -------
    ReducedModel
        Return reduced model and associated metadata

    """
    solution = ct.Solution(model_file, phase_name)
    species_removed = [sp for sp in solution.species_names
                       if importance_coeffs[sp] < threshold 
                       and sp not in species_safe
                       ]
    
    if (previous_model and 
        len(species_removed) == solution.n_species - previous_model.model.n_species
        ):
        return previous_model

    #print(species_removed)
    # Cut the exclusion list from the model.
    reduced_model = trim(
        model_file, species_removed, f'reduced_{model_file}', phase_name=phase_name
        )
    #reduced_model_filename = soln2cti.write(
    #    reduced_model, f'reduced_{reduced_model.n_species}.cti', path=path
    #    )
    #print(reduced_model.n_species)
    #print(f'reduced_{reduced_model.n_species}.yaml')
    
    #print(reduced_model.n_reactions)

    #for r in reduced_model.reactions():
    #  if hasattr(r, "third_body") and r.third_body is not None:
    #    for sp in r.third_body.efficiencies:
    #        if sp not in reduced_model.species_names:
    #            print(" Missing species in third body:", sp)

    #for r in reduced_model.reactions():
    #    spcs = set(r.reactants.keys()) | set(r.products.keys())
    #    if 'AR' in spcs:
    #       print(reaction, spcs)
    #    if r.equation == '2 O + AR <=> O2 + AR':
    #        print(r, spcs)
    #print(reduced_model.n_species, reduced_model.n_reactions)
    #print(solution.n_species, solution.n_reactions)
    with tempfile.TemporaryDirectory() as tmp_dir:
        candidate_file = os.path.join(tmp_dir, f'reduced_{reduced_model.n_species}.yaml')
        reduced_model.write_yaml(candidate_file)
        reduced_model_metrics_idt, reduced_model_metrics_psr, reduced_model_metrics_plflame = sample_metrics(
            candidate_file, ignition_conditions, psr_conditions, plflame_conditions,
            phase_name=phase_name, num_threads=num_threads, path=path
            )


    error_idt=0
    error_psr = 0
    error_plflame = 0

    if ignition_conditions:
    
        error_idt = calculate_error(sampled_metrics_idt, reduced_model_metrics_idt)

    if psr_conditions:
        error_psr = calculate_error_psr(sampled_metrics_psr, reduced_model_metrics_psr)

    if plflame_conditions:
        error_plflame = calculate_error_plflame(sampled_metrics_plflame, reduced_model_metrics_plflame)



    return ReducedModel(
        model=reduced_model, filename='',
        error_idt=error_idt, error_psr=error_psr , error_plflame=error_plflame
        )


def run_drgep(model_file, ignition_conditions, psr_conditions, plflame_conditions,
              error_limit, species_targets, species_safe, phase_name='',
              threshold_upper=None, num_threads=1, path='', id = ''
              ):
    """Main function for running DRGEP reduction with a single error limit.

    Thin wrapper around :func:`run_drgep_multi`; see it for the parameters.

    Returns
    -------
    ReducedModel
        Return reduced model and associated metadata
    """
    results = run_drgep_multi(
        model_file, ignition_conditions, psr_conditions, plflame_conditions,
        [error_limit], species_targets, species_safe, phase_name=phase_name,
        threshold_upper=threshold_upper, num_threads=num_threads, path=path, id=id,
    )
    return results[error_limit]


def run_drgep_multi(model_file, ignition_conditions, psr_conditions, plflame_conditions,
                    error_limits, species_targets, species_safe, phase_name='',
                    threshold_upper=None, num_threads=1, path='', id=''
                    ):
    """Run DRGEP reduction for several error limits while sharing the expensive work.

    The detailed-model sampling, the DRGEP adjacency matrices and the importance
    coefficients are computed once. Every reduced candidate (identified by the set
    of removed species) is simulated at most once and its errors are reused by all
    error limits, so the threshold searches of larger limits only simulate the
    candidates that smaller limits did not reach.

    Parameters
    ----------
    model_file : str
        Original model file
    ignition_conditions : list of InputIgnition
        List of autoignition initial conditions.
    psr_conditions : list of InputPSR
        List of PSR simulation conditions.
    flame_conditions : list of InputLaminarFlame
        List of laminar flame simulation conditions.
    error_limits : list of float
        Maximum allowable error levels; one reduced model is produced for each.
    species_targets : list of str
        List of target species names
    species_safe : list of str
        List of species names to always be retained
    phase_name : str, optional
        Optional name for phase to load from CTI file (e.g., 'gas').
    threshold_upper : float, optional
        Upper threshold (epsilon^*) to identify limbo species for sensitivity analysis
    num_threads : int, optional
        Number of CPU threads to use for performing simulations in parallel.
        Optional; default = 1, in which the multiprocessing module is not used.
        If 0, then use the available number of cores minus one. Otherwise,
        use the specified number of threads.
    path : str, optional
        Optional path for writing files

    Returns
    -------
    dict of float to ReducedModel
        Reduced model and associated metadata for each error limit

    """
    solution = ct.Solution(model_file, phase_name)
    assert species_targets, 'Need to specify at least one target species.'
    assert error_limits, 'Need to specify at least one error limit.'

    nbr_species_start = solution.n_species
    nbr_reactions_start = solution.n_reactions

    # first, sample thermochemical data and generate metrics for measuring error
    # (e.g, ignition delays). Also produce adjacency matrices for graphs, which
    # will be used to produce graphs for any threshold value.
    (sampled_metrics_idt, sampled_metrics_psr, sampled_metrics_plflame,
     sampled_data, valid_ignition_conditions) = sample(
        model_file, ignition_conditions, psr_conditions, plflame_conditions, phase_name=phase_name, num_threads=num_threads, path=path
        )
    # Keep downstream sensitivity analysis aligned with the detailed-model baseline.
    ignition_conditions[:] = valid_ignition_conditions

    matrices = []
    for state in sampled_data:
        matrices.append(create_drgep_matrix((state[0], state[1], state[2:]), solution))

    # For DRGEP, find the overall interaction coefficients for all species
    # using the maximum over all the sampled states
    importance_coeffs = get_importance_coeffs(
        solution.species_names, species_targets, matrices
        )

    detailed = ReducedModel(model=solution, filename=model_file, error_idt=0.0,
                            error_psr=0.0, error_plflame=0.0)
    # Candidates evaluated so far, keyed by the species they remove. Shared by
    # all error limits: a candidate's error does not depend on the limit.
    evaluated = {(): detailed}

    def evaluate(threshold):
        removed = tuple(sorted(
            sp for sp in solution.species_names
            if importance_coeffs[sp] < threshold and sp not in species_safe
        ))
        if removed not in evaluated:
            evaluated[removed] = reduce_drgep(
                model_file, species_safe, threshold, importance_coeffs,
                ignition_conditions, psr_conditions, plflame_conditions,
                sampled_metrics_idt, sampled_metrics_psr, sampled_metrics_plflame,
                phase_name=phase_name, previous_model=None, num_threads=num_threads,
                path=path, id=id,
            )
        else:
            logging.debug('Reusing evaluated candidate at threshold %.2e', threshold)
        return evaluated[removed]

    results = {}
    for error_limit in error_limits:
        best = _search_threshold(evaluate, detailed, error_limit)
        results[error_limit] = _finalize_reduction(
            best, model_file, error_limit, importance_coeffs, species_safe,
            threshold_upper, nbr_species_start, nbr_reactions_start, id,
        )

    logging.info(
        'DRGEP: %d distinct reduced candidates simulated for %d error limit(s).',
        len(evaluated) - 1, len(error_limits),
    )

    # remove autoignition data at the end of the mechanism reduction
    for leftover in ('temp/ignition_data.dat', 'temp/ignition_output.txt'):
        if os.path.exists(leftover):
            os.remove(leftover)

    return results


def _search_threshold(evaluate, detailed, error_limit):
    """Increase the DRGEP threshold until the error limit is exceeded.

    Returns the last candidate that satisfies every configured error limit.
    """
    logging.info(f'Beginning DRGEP reduction loop (error limit {error_limit}%)')
    logging.info(45 * '-')
    logging.info('Threshold | Number of species | Max error idt (%) | Max error psr (%) | Max error lbv (%)' )

    best = detailed
    accepted_any = False
    threshold = 0.01
    threshold_increment = 0.01

    while threshold <= 1.0:
        candidate = evaluate(threshold)
        over_limit = (
            candidate.error_idt > error_limit
            or candidate.error_psr > error_limit
            or candidate.error_plflame > error_limit
        )

        if over_limit:
            if not accepted_any:
                threshold /= 10
                threshold_increment /= 10
                if threshold <= 1e-6:
                    raise SystemExit(
                        'Threshold value dropped below 1e-6 without producing viable reduced model'
                    )
                logging.info('Threshold value too high, reducing by factor of 10')
                continue
            break

        logging.info(
            f'{threshold:^9.2e} | {candidate.model.n_species:^17} | '
            f'{candidate.error_idt:^17.2f} | {candidate.error_psr:^17.2f} | '
            f'{candidate.error_plflame:^17.2f}'
        )
        best = candidate
        accepted_any = True
        threshold += threshold_increment

    return best


def _finalize_reduction(best, model_file, error_limit, importance_coeffs, species_safe,
                        threshold_upper, nbr_species_start, nbr_reactions_start, id):
    """Write the reduced model and its metrics for one error limit."""
    final_file = reduced_model_path(model_file, error_limit, best.model.n_species, id=id)
    best.model.write_yaml(final_file)
    # Fresh list: candidates are shared between error limits.
    reduced_model = best._replace(filename=final_file, limbo_species=[])

    if threshold_upper:
        for sp in reduced_model.model.species_names:
            if importance_coeffs[sp] < threshold_upper and (sp not in species_safe):
                reduced_model.limbo_species.append(sp)

    logging.info(45 * '-')
    logging.info('DRGEP reduction complete.')
    logging.info(f'Skeletal model: {reduced_model.model.n_species} species and '
                 f'{reduced_model.model.n_reactions} reactions.'
                 )
    logging.info(f'Maximum error idt: {reduced_model.error_idt:.2f}%')
    logging.info(f'Maximum error psr: {reduced_model.error_psr:.2f}%')
    logging.info(f'Maximum error lbv: {reduced_model.error_plflame:.2f}%')

    logging.info('Final reduced model saved as ' + reduced_model.filename)

    ################
    # Save metrics #
    ################
    # Percentages are real percentages (0-100); counts are absolute, with the detailed model's counts.
    n_species = reduced_model.model.n_species
    n_reactions = reduced_model.model.n_reactions
    metrics_pickle = {
                    "maximum_idt_error_percent": reduced_model.error_idt,
                    "remaining_species_percent": 100.0 * n_species / nbr_species_start,
                    "remaining_reactions_percent": 100.0 * n_reactions / nbr_reactions_start,
                    "n_species": n_species,
                    "n_reactions": n_reactions,
                    "detailed_n_species": nbr_species_start,
                    "detailed_n_reactions": nbr_reactions_start,
                }

    today = date.today().strftime("%Y-%m-%d")

    with open("outputs/reduced_mechanisms/metrics/" + today + f"-{id}-" + model_file.removeprefix("data/detailed_mechanisms/").removesuffix(".yaml") + f"-error{error_limit}-metrics.pkl", "wb") as f:
                    pickle.dump(metrics_pickle, f)

    return reduced_model


def retrieve_next_ID():

    directory = "outputs/reduced_mechanisms/"

    today = date.today().strftime("%Y-%m-%d")

    # Find files starting with today's date
    files_today = [
        f for f in os.listdir(directory)
        if f.startswith(today)
    ]

    # Extract existing IDs
    ids = []

    for filename in files_today:
        match = re.search(rf"^{today}-ID(\d{{3}})-", filename)

        if match:
            ids.append(int(match.group(1)))

    # Determine next ID
    if ids:
        next_id = max(ids) + 1
    else:
        next_id = 1

    # Format as ID001, ID002, ...
    new_id = f"ID{next_id:03d}"

    return new_id
