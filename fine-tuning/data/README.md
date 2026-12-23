# Combustion-agent synthetic instruction dataset (revision 3)

20,000 examples: `train.jsonl` 16,000, `validation.jsonl` 2,000, `test.jsonl` 2,000. Revision 2 (4,000 examples, H2 and NH3 only) is kept in `archive-4k-revision2/`.

Each line has a system, a user and an assistant message plus `metadata`. The assistant message holds `input_parameters` (the only part used for training), `provenance` and `explicit_anchors` (the values the user gave, used for scoring).

The adapter must be retrained: the system prompt changed. It now says to copy given values and mechanism names and to fill in what is missing.

## Labelling rules

- The same information always gives the same label. Defaults come from the table below, never from random windows.
- **Given range:** copied, with its unit. **Given single value:** widened. Pressure ±25%. Equivalence ratio ±0.2 (lower bound at least 0.2, unless the given value is lower). Autoignition temperature -100/+200 K. Flamelet temperature: from the value to +100 K below 400 K, otherwise ±100 K. The same steps are used in °C, and ×1.8 in °F.
- **"up to X" for pressure:** from the default lower bound to X. "Atmospheric" is 0.9–1.1 atm.
- **"lean" / "rich" / "stoichiometric"** without a number: up to 1 / from 1 / 0.8–1.2. A lambda value is turned into 1/lambda.
- **Which temperature range:** inlet, preheat and unburned-gas temperatures go to flamelet; ignition, end-of-compression and shock-tube temperatures go to autoignition. Without a label, below 750 K is flamelet and above is autoignition. Turbine-inlet, wall and steam values in the text are ignored.
- **One temperature unit for both ranges.** If the user writes °C or °F, the default range is expressed in it too (K - 273; K × 9/5 - 460).
- **Mechanism:** the exact text the user typed, even if unknown. Null if none is named, if the user hesitates between two, or rejects one. Solvers, burners and paper authors are not mechanisms.
- **Fuel:** formulas and mole fractions. Default mixtures: natural gas CH4/C2H6/C3H8 0.90/0.07/0.03; syngas H2/CO 0.5/0.5; biogas CH4/CO2 0.6/0.4; LPG C3H8/C4H10 0.6/0.4; hydrogen-enriched methane or natural gas 20% H2; NH3/H2 and NH3/CH4 without numbers 0.5/0.5. Cracked NH3 follows NH3 -> 0.5 N2 + 1.5 H2. Coke oven, producer, wood and blast furnace gas compositions are typical values.
- **Target species:** the ones the user lists; otherwise the fuel, OH, CO for carbon fuels, HO2 with H2, and NO, NO2, N2O with NH3 or when NOx is mentioned.
- **No fuel in the prompt:** fuel and species are null, so the agent can ask.

## Default ranges (when the user gives nothing)

For pure NH3 the autoignition range starts 200 K higher.

| Application | Examples | Pressure (bar) | Autoignition T (K) | Flamelet T (K) | Equivalence ratio |
|---|---:|---|---|---|---|
| heavy_duty_gas_turbine | 2138 | 10–30 | 900–1800 | 600–800 | 0.3–1.2 |
| laboratory_flame | 1902 | 0.9–10 | 1000–1800 | 290–500 | 0.5–1.6 |
| industrial_burner_furnace | 1840 | 0.9–1.5 | 1000–1900 | 290–700 | 0.5–1.4 |
| spark_ignition_engine | 1797 | 10–80 | 800–1300 | 500–900 | 0.5–1.4 |
| micro_gas_turbine | 1520 | 2–6 | 900–1800 | 450–950 | 0.2–1.2 |
| aircraft_gas_turbine | 1468 | 5–50 | 900–1800 | 450–950 | 0.3–1.6 |
| compression_ignition_engine | 1418 | 40–150 | 800–1300 | 600–1000 | 0.3–2 |
| ignition_experiment | 1103 | 1–50 | 900–2000 | 300–500 | 0.5–2 |
| mild_combustion | 939 | 0.9–1.5 | 1000–1800 | 300–900 | 0.5–1.3 |
| boiler | 862 | 0.9–1.5 | 1000–1900 | 290–700 | 0.5–1.4 |
| safety_explosion | 767 | 0.9–10 | 900–1600 | 250–400 | 0.3–2.5 |
| not_stated | 688 | 1–40 | 1000–1800 | 300–800 | 0.5–1.5 |
| gas_turbine_generic | 676 | 2–40 | 900–1800 | 450–900 | 0.3–1.4 |
| hcci_rcci_engine | 593 | 20–100 | 800–1200 | 500–900 | 0.2–0.8 |
| engine_generic | 462 | 10–100 | 800–1300 | 500–900 | 0.3–1.6 |
| domestic_burner | 378 | 0.9–1.5 | 1000–1900 | 290–700 | 0.5–1.4 |
| sequential_combustor | 292 | 15–30 | 1000–1800 | 900–1300 | 0.3–1.2 |
| detonation_engine | 280 | 1–40 | 1000–2000 | 300–600 | 0.6–1.5 |
| rocket_combustor | 233 | 30–200 | 1000–2500 | 250–700 | 0.5–2.5 |
| micro_or_porous_combustor | 204 | 0.9–2 | 1000–1800 | 290–700 | 0.4–1.4 |
| scramjet_ramjet | 164 | 0.5–5 | 1000–1800 | 300–1200 | 0.3–1.5 |
| flare | 155 | 0.9–1.1 | 1000–1800 | 250–400 | 0.5–2 |
| reformer_partial_oxidation | 121 | 1–30 | 1000–1800 | 500–900 | 1.5–4 |

These are engineering estimates accepted by the project owner, not measured data. `generator/check_ignition.py` runs constant-volume ignition at the coldest corner of every row for 17 representative fuels with the mechanisms in `data/detailed_mechanisms`: all cases reach the +400 K ignition criterion within 25 s.

## Content

| Fuel group | Examples |
|---|---:|
| CH4 | 2961 |
| NH3/H2 | 2195 |
| natural gas | 2170 |
| H2 | 2099 |
| CH4/H2 | 1675 |
| NH3 | 1640 |
| syngas | 1084 |
| NH3/CH4 | 1031 |
| biogas | 886 |
| natural gas/H2 | 706 |
| CH3OH | 677 |
| C3H8/LPG | 654 |
| cracked NH3 | 482 |
| not_stated | 416 |
| C2H5OH | 393 |
| C2 fuels | 375 |
| DME | 300 |
| other gases | 256 |

| Simulation type | Examples |
|---|---:|
| not_stated | 5199 |
| LES | 3412 |
| RANS | 2583 |
| DNS | 1623 |
| CFD | 1158 |
| 0D reactor | 917 |
| 1D flame | 848 |
| flamelet | 789 |
| URANS | 768 |
| reactor network | 586 |
| finite rate | 563 |
| hybrid | 540 |
| PDF | 372 |
| 2D laminar | 321 |
| CMC | 173 |
| thermoacoustic | 74 |
| engine model | 74 |

| Mechanism in the prompt | Examples |
|---|---:|
| none | 9032 |
| on_disk | 5350 |
| published | 2725 |
| misleading | 1961 |
| private | 932 |

Detail: {'detailed': 4887, 'vague': 4989, 'partial': 10124}. Vague = no numbers for the conditions, partial = one or two, detailed = pressure, temperature and equivalence ratio.
User: {'expert': 5814, 'novice': 6329, 'mid': 7857}. Prompts are sentences, emails, keyword lines or key-value lists; some contain typos.

## Splits

No prompt, and no prompt that differs only in its numbers, appears in two splits. Some wordings and 35 of the mechanism names in the test set never occur in training. Vague prompts about the same case have the same label by design, also across splits.

## Limits of the agent to know about (not changed here)

- `match_mechanism` maps some names of mechanisms you do not have to a file you do have: "CRECK C1-C3" to CRECK-2012-H2-H-v1212, "GRI-Mech 1.2" to GRI3.0, "Burke 2016" to Burke-2012, "Li 2004" to Li-Konnov-2019. It does not recognise "gri30.yaml" or "GRIMech 3.0".
- The regime keywords burner, furnace, DNS, LES, RANS and others are dropped, and "non-premixed" becomes "premixed", because the database has no such keywords.
- Two-component fuels are swept from 0 to 100%, so biogas and fully cracked NH3 are also run as pure CO2 or N2.
- The psig conversion is wrong, so gauge pressures are not in the dataset.
- The oxidizer is always air.
- `metrics.py` has no score yet for a correctly copied mechanism name.

## Regenerate

    cd generator && python make_dataset.py --out ..

Edit ranges, fuels' weights and wordings in `generator/banks.py` and `make_dataset.py`. Then run `python src/validate_dataset.py --config configs/qlora.yaml` from `fine-tuning/`.
