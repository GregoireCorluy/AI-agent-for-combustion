"""Deterministic normalization and validation of extracted input parameters."""
import difflib
import re
import os
import unicodedata
from pathlib import Path
import cantera as ct
from rapidfuzz import process, fuzz
from .parameters import InputParameters, FuelComponent
from .database import MechanismDatabase

class ParameterValidator:
    def __init__(self, database_path, mechanism_dir="data/detailed_mechanisms"):
        # The database is only used for the application-regime keywords; mechanism names and
        # fuel species are checked against the mechanism files in mechanism_dir.
        self.database_path = database_path
        self.mechanism_dir = Path(mechanism_dir)
        self._species_cache: dict[Path, tuple[float, list[str]]] = {}

    def available_mechanisms(self) -> list[str]:
        """Names of the detailed mechanisms available on disk (YAML file names without extension)."""
        return sorted(path.stem for path in self.mechanism_dir.glob("*.yaml"))

    def validate(self, params):
        params = params.model_copy(deep=True)
        messages = []
        params, current = self.convert_mechanism_name(params); messages.extend(current)
        database = MechanismDatabase(self.database_path)
        params.application_regime = match_application_regimes(params.application_regime, database.get_unique_application_regime())
        params, current = self.convert_units(params); messages.extend(current)
        params, current = self.convert_fuel_names(params); messages.extend(current)
        params, current = self.standardize_species(params); messages.extend(current)
        params, current = self.validate_species(params); messages.extend(current)
        params, current = self.add_default_retained_species(params); messages.extend(current)
        return params, messages

    def validate_species(self,
                        input_parameters: InputParameters,
                        ) -> tuple[InputParameters, list[str]]:
        """ Validates the species in the input parameters against the mechanism's species."""

        messages = []

        if input_parameters.mechanism is None:
            return input_parameters, messages

        mechanism_species = self.mechanism_species(input_parameters.mechanism)
        spelling = {name.upper(): name for name in mechanism_species}

        for field_name in ["retained_species", "target_species"]:

            species_list = getattr(input_parameters, field_name)

            # Keep None as None
            if species_list is None:
                continue

            valid_species = []
            removed_species = []

            for species in species_list:

                # Case-insensitive, using the mechanism's own spelling (e.g. nc7h16 -> NC7H16)
                found = spelling.get(species.upper())
                if found is not None:
                    valid_species.append(found)
                else:
                    removed_species.append(species)

            # Remove duplicates while preserving order
            valid_species = list(dict.fromkeys(valid_species))

            setattr(
                input_parameters,
                field_name,
                valid_species if valid_species else None,
            )

            if removed_species:
                removed_species = list(dict.fromkeys(removed_species))
                message = (f"Removed species from {field_name.replace('_', ' ')} because not present "
                           f"in mechanism: {removed_species}")
                # Suggest only for species found in no mechanism at all (likely typos). A species
                # from another mechanism or a group expansion (NOx -> N2O) is simply absent here.
                hints = []
                for species in removed_species:
                    if not self.mechanisms_containing(species):
                        similar = similar_species(species, mechanism_species)
                        if similar:
                            hints.append(f"{species} -> {similar}")
                if hints:
                    message += f". Similar species in this mechanism (possible typo): {'; '.join(hints)}"
                messages.append(message)

        return input_parameters, messages

    def convert_units(self, input_parameters: InputParameters):

        messages = []

        # -------------------------
        # Temperature
        # -------------------------
        temperature_fields = (
            "temperature_autoignition_start",
            "temperature_autoignition_end",
            "temperature_flamelet_start",
            "temperature_flamelet_end",
        )
        if any(getattr(input_parameters, name) is not None for name in temperature_fields):

            if input_parameters.temperature_unit is None:
                messages.append(
                    "Temperature unit is missing. The agent must ask the user "
                    "to specify the temperature unit before continuing."
                )

            else:
                unit = input_parameters.temperature_unit.strip().lower()

                temperature_unit_aliases = {
                    # Kelvin
                    "k": "k",
                    "kelvin": "k",
                    "kelvins": "k",
                    "°k": "k",

                    # Celsius
                    "c": "c",
                    "°c": "c",
                    "celsius": "c",
                    "degrees celsius": "c",

                    # Fahrenheit
                    "f": "f",
                    "°f": "f",
                    "fahrenheit": "f",
                    "degrees fahrenheit": "f",
                }

                unit = temperature_unit_aliases.get(unit)

                temperature_conversions = {
                    "k":  lambda x: x,
                    "c":  lambda x: x + 273.15,
                    "f":  lambda x: (x - 32) * 5 / 9 + 273.15,

                }

                if unit not in temperature_conversions:
                    messages.append(
                        f"Unknown temperature unit '{input_parameters.temperature_unit}'. "
                        "The agent must ask the user to clarify the temperature unit."
                    )

                    input_parameters.temperature_unit = None

                elif unit in ["k"]:
                    input_parameters.temperature_unit = "K"

                else:
                    conversion = temperature_conversions[unit]

                    old_unit = input_parameters.temperature_unit
                    old_ranges = {
                        "autoignition": (
                            input_parameters.temperature_autoignition_start,
                            input_parameters.temperature_autoignition_end,
                        ),
                        "flamelet": (
                            input_parameters.temperature_flamelet_start,
                            input_parameters.temperature_flamelet_end,
                        ),
                    }

                    for field in temperature_fields:
                        value = getattr(input_parameters, field)
                        if value is not None:
                            setattr(input_parameters, field, conversion(value))

                    input_parameters.temperature_unit = "K"

                    messages.append(
                        f"Autoignition and flamelet temperature ranges converted "
                        f"from '{old_unit}' to K: {old_ranges['autoignition']} and "
                        f"{old_ranges['flamelet']} to "
                        f"({input_parameters.temperature_autoignition_start}, "
                        f"{input_parameters.temperature_autoignition_end}) and "
                        f"({input_parameters.temperature_flamelet_start}, "
                        f"{input_parameters.temperature_flamelet_end}) K."
                    )

        # -------------------------
        # Pressure
        # -------------------------
        if (
            input_parameters.pressure_start is not None
            or input_parameters.pressure_end is not None
        ):

            if input_parameters.pressure_unit is None:
                messages.append(
                    "Pressure unit is missing. The agent must ask the user "
                    "to specify the pressure unit before continuing."
                )

            else:
                unit = input_parameters.pressure_unit.strip().lower()

                pressure_unit_aliases = {
                    # Pascal
                    "p": "pa",
                    "pa": "pa",
                    "pascal": "pa",
                    "pascals": "pa",

                    # Kilopascal
                    "kpa": "kpa",
                    "kilo pa": "kpa",
                    "kilopascal": "kpa",
                    "kilopascals": "kpa",
                    "kilo pascal": "kpa",
                    "kilo pascals": "kpa",

                    # Megapascal
                    "mpa": "mpa",
                    "mega pa": "mpa",
                    "megapascal": "mpa",
                    "megapascals": "mpa",
                    "mega pascal": "mpa",
                    "mega pascals": "mpa",

                    # Gigapascal
                    "gpa": "gpa",
                    "giga pa": "gpa",
                    "gigapascal": "gpa",
                    "gigapascals": "gpa",
                    "giga pascal": "gpa",
                    "giga pascals": "gpa",

                    # Bar
                    "bar": "bar",
                    "bars": "bar",

                    # Millibar
                    "milibar": "mbar",
                    "milibars": "mbar",
                    "millibar": "mbar",
                    "millibars": "mbar",
                    "mili bar": "mbar",
                    "mili bars": "mbar",
                    "milli bar": "mbar",
                    "milli bars": "mbar",

                    # Atmosphere
                    "atm": "atm",
                    "atmosphere": "atm",
                    "atmospheres": "atm",

                    # PSI
                    "psi": "psi",
                    "psia": "psi",
                    "psi a": "psi",
                    "psig": "psig",
                    "psi g": "psig",
                    "pounds per square inch": "psi",
                    "pound per square inch": "psi",
                    "pounds per square inch absolute": "psi",
                    "pounds per square inch gauge": "psig",

                    # KSI
                    "ksi": "ksi",
                    "ksia": "ksi",
                    "ksi a": "ksi",
                    "ksig": "ksig",
                    "ksi g": "ksig",
                    "kilopound per square inch": "ksi",
                    "kilopounds per square inch": "ksi",
                    "kip per square inch": "ksi",
                    "kips per square inch": "ksi",

                    # Torr
                    "torr": "torr",
                    "torrs": "torr",

                    # mmHg
                    "mmhg": "mmhg",
                    "mm hg": "mmhg",
                    "mm-hg": "mmhg",
                    "millimeter mercury": "mmhg",
                    "millimeters mercury": "mmhg",
                    "millimetre mercury": "mmhg",
                    "millimetres mercury": "mmhg",
                    "millimeter of mercury": "mmhg",
                    "millimeters of mercury": "mmhg",
                    "millimetre of mercury": "mmhg",
                    "millimetres of mercury": "mmhg",
                }

                unit = pressure_unit_aliases.get(unit)

                pressure_to_bar = {
                    "pa": 1e-5,
                    "kpa": 1e-2,
                    "mpa": 10.0,
                    "gpa": 1e4,

                    "bar": 1.0,
                    "mbar": 1e-3,

                    "atm": 1.01325,

                    "psi": 0.0689475729,
                    "ksi": 68.9475729,

                    "torr": 1.333223684e-3,
                    "mmhg": 1.333223684e-3,
                }
                gauge_units = {"psig", "ksig"}

                if unit not in pressure_to_bar:
                    messages.append(
                        f"Unknown pressure unit '{input_parameters.pressure_unit}'. "
                        "The agent must ask the user to clarify the pressure unit."
                    )

                    input_parameters.pressure_unit = None

                elif unit in ["bar"]:
                    input_parameters.pressure_unit = "bar"
                    
                else:
                    factor = pressure_to_bar[unit]
                    offset = 1.01325 if unit in gauge_units else 0.0

                    old_start = input_parameters.pressure_start
                    old_end = input_parameters.pressure_end
                    old_unit = input_parameters.pressure_unit

                    if old_start is not None:
                        input_parameters.pressure_start *= factor + offset

                    if old_end is not None:
                        input_parameters.pressure_end *= factor + offset

                    input_parameters.pressure_unit = "bar"

                    messages.append(
                        f"Pressure converted from '{old_unit}' to bar: "
                        f"{old_start}-{old_end} {old_unit} to "
                        f"{input_parameters.pressure_start}-"
                        f"{input_parameters.pressure_end} bar."
                    )

        return input_parameters, messages

    def add_default_retained_species(self,
                                        input_parameters: InputParameters,
                                    ) -> tuple[InputParameters, list[str]]:

        messages = []

        if (
            input_parameters.retained_species is None
            or input_parameters.mechanism is None
            or input_parameters.fuel is None
        ):
            return input_parameters, messages

        mechanism_species = set(self.mechanism_species(input_parameters.mechanism))

        original_species = list(input_parameters.retained_species)

        # Add fuel species
        default_species = [
            component.species
            for component in input_parameters.fuel
        ]

        # Add N2, He and Ar if present in the mechanism
        default_species.extend(
            species
            for species in ["N2", "O2", "He", "Ar"]
            if species in mechanism_species
        )

        # Add defaults while preserving existing order and avoiding duplicates
        retained_species = list(dict.fromkeys(
            input_parameters.retained_species + default_species
        ))

        input_parameters.retained_species = retained_species

        # Only report if the field actually changed
        if retained_species != original_species:
            added_species = [
                species
                for species in retained_species
                if species not in original_species
            ]

            messages.append(
                f"Added default species to retained species: {added_species}"
            )

        return input_parameters, messages

    def convert_mechanism_name(self, input_parameters):

        messages = []

        # No mechanism provided by the user
        if input_parameters.mechanism is None:
            return input_parameters, messages

        # Match against the mechanism files that actually exist (data/detailed_mechanisms/*.yaml),
        # so a matched name always has a file for DRGEP and the species checks.
        mechanism_names = self.available_mechanisms()

        user_mechanism = input_parameters.mechanism

        matched_mechanism, candidates = match_mechanism(
            user_mechanism,
            mechanism_names,
        )

        # A matching mechanism was found
        if matched_mechanism is not None:

            # Only report a conversion if the name was actually changed
            if user_mechanism.strip() != matched_mechanism:
                messages.append(
                    f"MECHANISM: The mechanism name '{user_mechanism}' "
                    f"was matched to the available mechanism '{matched_mechanism}'."
                )

            input_parameters.mechanism = matched_mechanism

        # Several mechanisms fit equally well: let the user choose
        elif candidates:

            messages.append(
                f"MECHANISM: The mechanism name '{user_mechanism}' "
                f"matches several available mechanisms: {candidates}. "
                f"The mechanism parameter has been set to None; ask the user which one to use."
            )

            input_parameters.mechanism = None

        # No matching mechanism was found
        else:

            messages.append(
                f"MECHANISM: The mechanism name '{user_mechanism}' "
                f"does not match any available mechanism. "
                f"The mechanism parameter has been set to None and must be "
                f"provided again by the user. Available mechanisms: {mechanism_names}."
            )

            input_parameters.mechanism = None

        return input_parameters, messages

    def standardize_species(self, input_parameters: InputParameters
                            ) -> InputParameters:

        messages = []

        for field_name in ["retained_species", "target_species"]:

            species_list = getattr(input_parameters, field_name)

            if not species_list:
                continue

            standardized_species = []
            not_recognized_species = []

            for species in species_list:
                result = standardize_species_name(species)

                if result is not None:
                    standardized_species.extend(result)
                else:
                    not_recognized_species.append(species)

            # Remove duplicates while preserving order
            standardized_species = list(dict.fromkeys(standardized_species))

            # TO MODIFY: only if standardized species is not None4
            # TO CHECK if correct (when empty)
            if standardized_species:
                messages.append(f"List of species provided by the user {standardized_species} recognized for {field_name}")
            if not_recognized_species:
                message = (f"List of species provided by the user {not_recognized_species} "
                           f"not recognized as chemical species for {field_name}")
                hints = [f"{name} -> {similar}" for name in not_recognized_species
                         if (similar := similar_names(name))]
                if hints:
                    message += f". Similar species names (possible typo): {'; '.join(hints)}"
                messages.append(message)

            setattr(
                input_parameters,
                field_name,
                standardized_species if standardized_species else None,
            )
                 

        return input_parameters, messages

    def convert_fuel_names(self, input_parameters):

        messages = []

        # No fuel provided by the user
        if not input_parameters.fuel:
            return input_parameters, messages

        # --------------------------------------------------------
        # 1. Standardize fuel species names (common name -> formula)
        # --------------------------------------------------------

        standardized_fuel = []

        for component in input_parameters.fuel:

            user_species = component.species

            if user_species is None:
                messages.append(
                    "FUEL: A fuel component has no species name."
                )
                continue

            standardized_species = standardize_fuel_species(
                user_species
            )

            if standardized_species is None:
                messages.append(
                    f"FUEL: The fuel species '{user_species}' "
                    f"could not be recognized."
                )
                continue

            if user_species.strip() != standardized_species:
                messages.append(
                    f"FUEL: The fuel species '{user_species}' "
                    f"was standardized to '{standardized_species}'."
                )

            standardized_fuel.append(
                FuelComponent(
                    species=standardized_species,
                    fraction=component.fraction,
                )
            )

        # If one or more species could not be standardized
        if len(standardized_fuel) != len(input_parameters.fuel):
            input_parameters.fuel = None
            return input_parameters, messages

        input_parameters.fuel = standardized_fuel

        # --------------------------------------------------------
        # 2. Check the fuel species against the mechanism files
        # --------------------------------------------------------

        if input_parameters.mechanism is not None:
            # A mechanism is selected: use its own spelling of each species (e.g. nC7H16 vs
            # NC7H16). A fuel it lacks is kept and reported as a conflict (fuel_mechanism_conflicts),
            # since either the fuel or the mechanism may be the wrong value.
            spelling = {sp.upper(): sp for sp in self.mechanism_species(input_parameters.mechanism)}
            for component in input_parameters.fuel:
                species = spelling.get(component.species.upper())
                if species is None and not self.mechanisms_containing(component.species):
                    # In no mechanism at all: a typo or an unknown species, not a mechanism choice.
                    similar = similar_species(component.species, self.all_species())
                    messages.append(
                        f"FUEL: The fuel species '{component.species}' is not present in any available "
                        f"mechanism."
                        + (f" Similar species: {similar} (possible typo)." if similar else "")
                        + " The fuel parameter has been set to None and must be provided again by the user."
                    )
                    input_parameters.fuel = None
                    return input_parameters, messages
                if species is None:
                    similar = similar_species(component.species, spelling.values())
                    messages.append(
                        f"FUEL: The fuel species '{component.species}' is not present in the selected "
                        f"mechanism '{input_parameters.mechanism}'. Mechanisms containing it: "
                        f"{self.mechanisms_containing(component.species)}."
                        + (f" Similar species in this mechanism: {similar} (possible typo)." if similar else "")
                        + " Ask the user whether to change the mechanism or the fuel."
                    )
                elif species != component.species:
                    messages.append(
                        f"FUEL: The fuel species '{component.species}' is written '{species}' in "
                        f"the mechanism '{input_parameters.mechanism}'."
                    )
                    component.species = species
            return input_parameters, messages

        # No mechanism selected yet: the fuel must exist in at least one available mechanism.
        for component in input_parameters.fuel:
            containing = self.mechanisms_containing(component.species)
            if not containing:
                similar = similar_species(component.species, self.all_species())
                messages.append(
                    f"FUEL: The fuel species '{component.species}' is not present in any available "
                    f"mechanism."
                    + (f" Similar species: {similar} (possible typo)." if similar else "")
                    + " The fuel parameter has been set to None and must be provided again by the user."
                )
                input_parameters.fuel = None
                return input_parameters, messages
            messages.append(
                f"FUEL: The fuel species '{component.species}' is available in the mechanisms: {containing}."
            )

        return input_parameters, messages

    # ------------------------------------------------------------------
    # Species of the available mechanisms (cached: large mechanisms take seconds to load)
    # ------------------------------------------------------------------

    def mechanism_species(self, mechanism: str) -> list[str]:
        """Species names of a detailed mechanism, read once per file version."""
        path = self.mechanism_dir / f"{mechanism}.yaml"
        mtime = path.stat().st_mtime
        cached = self._species_cache.get(path)
        if cached is None or cached[0] != mtime:
            cached = (mtime, list(ct.Solution(str(path)).species_names))
            self._species_cache[path] = cached
        return cached[1]

    def all_species(self) -> set[str]:
        """Union of the species of all available mechanisms."""
        names: set[str] = set()
        for mechanism in self.available_mechanisms():
            try:
                names.update(self.mechanism_species(mechanism))
            except Exception:
                continue
        return names

    def mechanisms_containing(self, species: str) -> list[str]:
        """Available mechanisms that contain the species (case-insensitive)."""
        wanted = species.upper()
        found = []
        for mechanism in self.available_mechanisms():
            try:
                names = self.mechanism_species(mechanism)
            except Exception:  # an unreadable file must not break validation
                continue
            if any(name.upper() == wanted for name in names):
                found.append(mechanism)
        return found

    def fuel_mechanism_conflicts(self, params: InputParameters) -> list[str]:
        """Fuel species missing from the selected mechanism; these block DRGEP until resolved."""
        if not params.fuel or params.mechanism is None:
            return []
        try:
            names = {name.upper() for name in self.mechanism_species(params.mechanism)}
        except Exception:
            return []
        conflicts = []
        for component in params.fuel:
            if component.species and component.species.upper() not in names:
                # Worded without "fuel" on purpose: tools.py treats errors naming a field as missing.
                conflicts.append(
                    f"mechanism mismatch: species {component.species} is not in mechanism "
                    f"'{params.mechanism}'; mechanisms containing it: "
                    f"{self.mechanisms_containing(component.species)}"
                )
        return conflicts

def similar_species(species: str, candidates, limit: int = 3) -> list[str]:
    """Species names close to a possibly mistyped one, for suggestions only (never applied)."""
    by_upper = {name.upper(): name for name in candidates}
    close = difflib.get_close_matches(species.upper(), list(by_upper), n=limit, cutoff=0.6)
    return [by_upper[name] for name in close]


def similar_names(text: str, limit: int = 3) -> list[str]:
    """Known species names close to an unrecognized one, as 'name (formula)', for suggestions only."""
    table = {**SPECIES_ALIASES, **SPECIES_GROUPS}
    names = [key for key in table if len(key) >= 4 and key.replace(" ", "").isalpha()]
    close = difflib.get_close_matches(normalize_name(text), names, n=limit, cutoff=0.6)
    return [f"{name} ({', '.join(table[name]) if isinstance(table[name], list) else table[name]})"
            for name in close]


def normalize_name(name: str) -> str:
    name = unicodedata.normalize("NFKD", name)
    name = name.lower()

    # Remove accents
    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    # Normalize separators
    name = re.sub(r"[-_/]+", " ", name)

    # Remove punctuation
    name = re.sub(r"[^\w\s]", "", name)

    # Normalize whitespace
    name = re.sub(r"\s+", " ", name).strip()

    return name

# Words that say nothing about which mechanism is meant (fuel, generic terms).
GENERIC_MECHANISM_WORDS = {
    "mech", "mechanism", "mechanisms", "model", "kinetic", "kinetics", "detailed", "reduced",
    "skeletal", "version", "the", "and", "with", "for", "only",
    "nh3", "ammonia", "h2", "hydrogen", "ch4", "methane", "fuel", "fuels",
}


def _distinctive_words(normalized: str) -> list[str]:
    """Words that identify a mechanism (author, name), e.g. 'konnov', 'gri', 'c3mech'."""
    return [word for word in normalized.split()
            if sum(char.isalpha() for char in word) >= 3 and word not in GENERIC_MECHANISM_WORDS]


def match_mechanism(
                    user_name: str,
                    mechanisms: list[str],
                    threshold: int = 50,
                    margin: int = 3,
                ) -> tuple[str | None, list[str]]:
    """Fuzzy-match a user mechanism name to one of the available mechanism names.

    Returns (match, []) for a clear match, (None, candidates) when several mechanisms fit
    equally well (the user must choose), and (None, []) when nothing fits.

    A distinctive word of the user's name (author or mechanism name, typos tolerated) must
    appear in the candidate, so a name like 'Okafor 2018' is not matched to another
    author's mechanism of the same year.
    """
    normalized_user = normalize_name(user_name)
    normalized_mechanisms = {normalize_name(name): name for name in mechanisms}

    if normalized_user in normalized_mechanisms:
        return normalized_mechanisms[normalized_user], []

    words = _distinctive_words(normalized_user)
    candidates = [
        normalized for normalized in normalized_mechanisms
        if not words or any(fuzz.partial_ratio(word, normalized) >= 80 for word in words)
    ]
    if not candidates:
        return None, []
    if words and len(candidates) == 1:
        # The distinctive word identifies a single mechanism (e.g. 'GRI-Mech 3.0' -> GRI3.0-1999-CH4).
        return normalized_mechanisms[candidates[0]], []

    # Rank by overall similarity, then by word overlap to break ties.
    scored = sorted(
        ((fuzz.WRatio(normalized_user, c), fuzz.token_set_ratio(normalized_user, c), c) for c in candidates),
        reverse=True,
    )
    best_wratio, best_tset, best = scored[0]
    if best_wratio < threshold:
        return None, []

    tied = [c for wratio, tset, c in scored
            if best_wratio - wratio <= margin and best_tset - tset <= margin]
    if len(tied) > 1:
        return None, [normalized_mechanisms[c] for c in tied]
    return normalized_mechanisms[best], []


def match_mechanism_name(
                            user_name: str,
                            mechanisms: list[str],
                            threshold: int = 50,
                        ) -> str | None:
    """Best match only (None if nothing fits or the name is ambiguous)."""
    return match_mechanism(user_name, mechanisms, threshold)[0]

def match_application_regimes(
                                user_keywords: list[str],
                                keywords: list[str],
                                threshold: int = 70,
                            ) -> list[str]:

    normalized_keywords = {
        normalize_name(keyword): keyword
        for keyword in keywords
    }

    if not user_keywords:
        return None

    matched_keywords = []

    for user_keyword in user_keywords:

        normalized_user = normalize_name(user_keyword)

        result = process.extractOne(
            normalized_user,
            normalized_keywords.keys(),
            scorer=fuzz.WRatio,
        )

        if result is None:
            continue

        matched_normalized, score, _ = result

        if score >= threshold:
            matched_keywords.append(
                normalized_keywords[matched_normalized]
            )

    if not matched_keywords:
        return None

    return matched_keywords

SPECIES_ALIASES = {
    "hydrogen": "H2",
    "h2": "H2",

    "oxygen": "O2",
    "o2": "O2",

    "nitrogen": "N2",
    "n2": "N2",

    "hydrogen atom": "H",
    "hydrogen radical": "H",
    "h": "H",

    "oxygen atom": "O",
    "oxygen radical": "O",
    "o": "O",

    "hydroxyl": "OH",
    "hydroxyl radical": "OH",
    "oh": "OH",

    "hydroperoxyl": "HO2",
    "hydroperoxyl radical": "HO2",
    "ho2": "HO2",

    "hydrogen peroxide": "H2O2",
    "h2o2": "H2O2",

    # Water
    "water": "H2O",
    "h2o": "H2O",

    "ammonia": "NH3",
    "nh3": "NH3",

    "amino": "NH2",
    "amino radical": "NH2",
    "nh2": "NH2",

    "amidogen": "NH",
    "amidogen radical": "NH",
    "nh": "NH",

    "nitrogen hydride": "NH",

    "methane": "CH4",
    "ch4": "CH4",

    "carbon monoxide": "CO",
    "co": "CO",

    "carbon dioxide": "CO2",
    "co2": "CO2",

    "nitric oxide": "NO",
    "nitrogen monoxide": "NO",
    "no": "NO",

    "nitrogen dioxide": "NO2",
    "no2": "NO2",

    "nitrous oxide": "N2O",
    "n2o": "N2O",

    "nitrogen atom": "N",
    "nitrogen radical": "N",
    "n": "N",

    "nitrogen trioxide": "NO3",
    "no3": "NO3",

    "nitrogen dioxide radical": "NO2",

    "nitrosyl": "HNO",
    "nitroxyl": "HNO",
    "hno": "HNO",

    "nitrosamine": "NH2NO",
    "nh2no": "NH2NO",
}

SPECIES_GROUPS = {
    "nox": ["NO", "NO2", "N2O"],
    "nitrogen oxides": ["NO", "NO2", "N2O"],

    "nhx": ["NH", "NH2", "NH3"],
    "hydrogen oxides": ["OH", "HO2", "H2O2", "H2O"],
}

# A chemical formula or mechanism species name: element-like tokens (C2H4, HCN, NC7H16, CH3OH).
_FORMULA_RE = re.compile(r"^(?:[A-Z][a-z]?\d*|[()*,\-])+$")


def looks_like_formula(text: str) -> bool:
    """True for formula-like input, which must never be fuzzy-matched (NH3, NH2, N2H3 differ by one
    character). Names such as 'hydrogen' or 'Ammonia' return False."""
    text = text.strip()
    if not text or " " in text:
        return False
    return any(char.isdigit() for char in text) or bool(_FORMULA_RE.match(text))


def _fuzzy_name_match(normalized: str, table: dict, threshold: int = 80, margin: int = 3):
    """Typo-tolerant match of a species *name* (e.g. 'hydorgen', 'amonia') against the name keys
    of table. Formula keys ('h', 'h2', 'nh3') are excluded: partial matching against them maps
    almost anything to H or H2. Returns None when no name is close enough, or when two names
    for different species are about equally close."""
    names = [key for key in table if len(key) >= 4 and key.replace(" ", "").isalpha()]
    scored = process.extract(normalized, names, scorer=fuzz.ratio, limit=5)
    if not scored or scored[0][1] < threshold:
        return None
    best = table[scored[0][0]]
    rivals = [table[key] for key, score, _ in scored[1:]
              if scored[0][1] - score <= margin and table[key] != best]
    return None if rivals else best


def standardize_species_name(
                                species: str,
                            ) -> list[str] | None:
    """Common name, group or formula -> list of species formulas.

    Exact aliases and groups first ('ammonia' -> NH3, 'NOx' -> NO, NO2, N2O). Formula-like input
    is returned unchanged (its existence is checked against the mechanism later). Other names are
    matched with typo tolerance. None if not recognized.
    """
    normalized = normalize_name(species)

    if normalized in SPECIES_ALIASES:
        return [SPECIES_ALIASES[normalized]]
    if normalized in SPECIES_GROUPS:
        return SPECIES_GROUPS[normalized].copy()

    if looks_like_formula(species):
        return [species.strip()]

    match = _fuzzy_name_match(normalized, {**SPECIES_ALIASES, **SPECIES_GROUPS})
    if match is None:
        return None
    return match.copy() if isinstance(match, list) else [match]


def standardize_fuel_species(
                                species: str,
                            ) -> str | None:
    """Common name or formula -> one fuel species formula (no groups). See standardize_species_name."""
    normalized = normalize_name(species)

    if normalized in SPECIES_ALIASES:
        return SPECIES_ALIASES[normalized]

    if looks_like_formula(species):
        return species.strip()

    return _fuzzy_name_match(normalized, SPECIES_ALIASES)


def preserve_existing_parameters(original: InputParameters,
                                filled: InputParameters,
                            ) -> InputParameters:

    for field_name in original.model_fields:
        original_value = getattr(original, field_name)

        if original_value is not None:
            setattr(filled, field_name, original_value)

    return filled
