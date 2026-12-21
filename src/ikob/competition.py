import logging
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from ikob import utils
from ikob.combined_weights import load_weight_matrix, weight_matrix_request
from ikob.datasource import DataKey, DataSource, DataType, SegsSource
from ikob.output_tables import assemble_income_tables

logger = logging.getLogger(__name__)

# The modality that combines all modes: per origin-destination pair the best weight of all modes is used (see D3).
# It describes everybody who competes for a destination, regardless of the mode they would use.
# The shared market variant of the competition divides by the reach of this modality, for every modality.
SHARED_MARKET_MODALITY = "Auto_OV_Fiets"


def competition_on_destinations(
    config,
    single_weights: DataSource,
    combined_weights: DataSource,
    reach: DataSource,
    *,
    selected_income: str | None = None,
    results: DataSource | None = None,
) -> DataSource:
    """
    For every zone it's determined if the zone has a (dis)advantage compared to other zones in reaching destinations.

    Corresponds to section D6 in the IKOB-algorithm.pdf.

    D6 defines a competition factor for residents that discounts
    destinations with many competing residents (Shen-type competitive accessibility).

    `reach` must hold the results of D5 (reachable population per destination zone, `Pot_totaal`).
    The population-weighted mean of the result over all zones equals the ratio of total destinations
    to total population, for every modality and income class.

    If a selected income is given, the full results cannot be assembled directly as they include overviews of
    competition across all income groups. The caller will have to call assemble_destination_outputs on the final datasource
    containing results for all income groups.
    """
    logger.info("Starting step: Compute competition on destinations")
    return competition(
        config,
        single_weights,
        combined_weights,
        reach,
        citizens=False,
        selected_income=selected_income,
        results=results,
    )


def competition_on_citizens(
    config,
    single_weights: DataSource,
    combined_weights: DataSource,
    reach: DataSource,
    *,
    selected_income: str | None = None,
    results: DataSource | None = None,
) -> DataSource:
    """
    For every zone it's determined if the zone has a (dis)advantage compared to other zones in attracting citizens.

    Corresponds to section D7 in the IKOB-algorithm.pdf.

    D7 is the "mirror" of D6: it defines a competition factor for jobs/destinations that discounts
    origins with many competing jobs/destinations.

    `reach` must hold the results of D4 (reachable destinations per origin zone, `Ontpl_totaal`).
    The destination-weighted mean of the result over all zones equals the ratio of total population
    to total destinations, for every modality and income class.

    If a selected income is given, the full results cannot be assembled directly as they include overviews of
    competition across all income groups. The caller will have to call assemble_destination_outputs on the final datasource
    containing results for all income groups.
    """
    logger.info("Starting step: Compute competition on citizens")
    return competition(
        config,
        single_weights,
        combined_weights,
        reach,
        citizens=True,
        selected_income=selected_income,
        results=results,
    )


def competition(
    config,
    single_weights: DataSource,
    combined_weights: DataSource,
    reach_source: DataSource,
    citizens: bool = True,
    *,
    selected_income: str | None = None,
    results: DataSource | None = None,
) -> DataSource:
    if citizens:
        msg = "Competition for citizens."
    else:
        msg = "Competition for destinations."
    logger.info(msg)

    project_config = config["project"]
    skims_config = config["skims"]
    distribution_config = config["verdeling"]
    part_of_days = skims_config["dagsoort"]
    advanced_config = config["geavanceerd"]

    scenario = project_config["verstedelijkingsscenario"]
    regimes = project_config["beprijzingsregime"]
    motive_name = project_config["motief"]["naam"]
    traveling_population_path = Path(project_config["motief"]["reizende populatie"])
    destinations_path = Path(project_config["motief"]["bestemmingsplaatsen"])
    car_possession_groups = advanced_config["welke_groepen"]
    electric_percentage = distribution_config["Percelektrisch"]

    base_groups = [
        "GratisAuto",
        "GratisAuto_GratisOV",
        "WelAuto_GratisOV",
        "WelAuto_vkAuto",
        "WelAuto_vkNeutraal",
        "WelAuto_vkFiets",
        "WelAuto_vkOV",
        "GeenAuto_GratisOV",
        "GeenAuto_vkNeutraal",
        "GeenAuto_vkFiets",
        "GeenAuto_vkOV",
        "GeenRijbewijs_GratisOV",
        "GeenRijbewijs_vkNeutraal",
        "GeenRijbewijs_vkFiets",
        "GeenRijbewijs_vkOV",
    ]
    groups = [f"{group}_{income}" for income in utils.INCOME_GROUPS for group in base_groups]

    modalities = ["Fiets", "Auto", "OV", "Auto_Fiets", "OV_Fiets", "Auto_OV", "Auto_OV_Fiets"]
    segs_source = SegsSource(config)

    destinations = segs_source.read(destinations_path.name, scenario=scenario)
    traveling_population = segs_source.read(traveling_population_path.name, scenario=scenario)

    citizens_or_destinations = traveling_population if citizens else destinations
    # The shares of the groups (see `distribution_matrix`) describe the traveling population in the *origin* zones.
    # So converting them to shares within an income class must always use the income distribution of the
    # traveling population, also when the competition is computed on destinations (D6). This is consistent with D4.
    population_income_shares = utils.population_to_distribution(traveling_population)

    subtopic_competition = "inwoners" if citizens else "bestemmingen"
    # Matches the suffix in potential_companies.py and employment_opportunities.py
    competition_filename_suffix = "Pot" if citizens else "Ontpl"
    competitions = results if results is not None else DataSource(config, DataType.COMPETITION)

    for car_possession_group in car_possession_groups:
        distribution_matrix = segs_source.read(
            "Verdeling_over_groepen",
            type_caster=utils.FLOAT_DTYPE,
            scenario=scenario,
            group=motive_name,
            modifier="alleen_autobezit" if car_possession_group == "alleen autobezit" else "",
            has_id_column=True,
        )

        for part_of_day in part_of_days:
            for i_income_group, income_group in enumerate(utils.INCOME_GROUPS):
                K = electric_percentage.get(income_group) / 100

                if selected_income is not None and income_group != selected_income:
                    continue
                general_possibility_totals = []
                general_shared_totals = []

                for modality in modalities:
                    reach_key = DataKey(
                        utils.INCOME_VECTOR_RESULT_ID,
                        part_of_day=part_of_day,
                        motive=motive_name,
                        modality=modality,
                        income=income_group,
                        group=car_possession_group,
                    )
                    # Section D6/D7: `reach` is the previously computed reachability used as denominator.
                    # - citizens=False (D6 / competition_on_destinations): `reach` comes from D5 / reachable_population and is destination-side potential (how many
                    #   residents can reach each destination zone).
                    # - citizens=True  (D7 / competition_on_citizens): `reach` comes from D4 / reachable_destinations and is origin-side reachable opportunities
                    #   (how many jobs/places residents in an origin zone can reach).
                    #
                    # Per mode variant: only competitors using the same modality are taken into account.
                    # Shared market variant: all competitors count, whatever mode they use (see docs section E2).
                    # The latter divides by the reach of the combination of all modes.
                    reach_per_mode = reach_source.get(reach_key)
                    reach_shared = reach_source.get(replace(reach_key, modality=SHARED_MARKET_MODALITY))

                    competition_for = partial(
                        _competition_for_reach,
                        numerator=citizens_or_destinations.T[i_income_group],
                        citizens=citizens,
                        groups=groups,
                        distribution_matrix=distribution_matrix,
                        income_shares=population_income_shares[:, i_income_group],
                        income_group=income_group,
                        ratio_electric=K,
                        single_weights=single_weights,
                        combined_weights=combined_weights,
                        modality=modality,
                        motive=motive_name,
                        regime=regimes,
                        part_of_day=part_of_day,
                    )

                    competition_per_mode = competition_for(reach_per_mode)
                    # For the modality that combines all modes both variants are the same.
                    competition_shared = (
                        competition_per_mode if modality == SHARED_MARKET_MODALITY else competition_for(reach_shared)
                    )

                    for vector_id, vector, totals in (
                        (utils.INCOME_VECTOR_RESULT_ID, competition_per_mode, general_possibility_totals),
                        (utils.INCOME_VECTOR_SHARED_RESULT_ID, competition_shared, general_shared_totals),
                    ):
                        key = DataKey(
                            id=vector_id,
                            part_of_day=part_of_day,
                            subtopic=subtopic_competition,
                            income=income_group,
                            motive=motive_name,
                            modality=modality,
                            group=car_possession_group,
                            is_intermediate=True,
                        )
                        competitions.set(key, vector)
                        totals.append(vector)

                for suffix, totals in (("conc", general_possibility_totals), ("concgedeeld", general_shared_totals)):
                    key = DataKey(
                        id=f"{competition_filename_suffix}_{suffix}",
                        part_of_day=part_of_day,
                        subtopic=subtopic_competition,
                        income=income_group,
                        motive=motive_name,
                        group=car_possession_group,
                        header=modalities,
                    )
                    competitions.set(key, utils.transpose(totals))

    if selected_income is None:
        assemble_competition_outputs(config, competitions, citizens=citizens)
    return competitions


def _competition_for_reach(
    reach,
    *,
    numerator,
    citizens: bool,
    groups,
    distribution_matrix,
    income_shares,
    income_group: str,
    ratio_electric: float,
    single_weights: DataSource,
    combined_weights: DataSource,
    modality: str,
    motive: str,
    regime: str,
    part_of_day: str,
):
    r"""
    Competition for one income class and modality, using `reach` as the denominator.

    The weights $G_{ghb}$ are indexed [origin h, destination b].

    - citizens=False (D6 / competition_on_destinations): `numerator` is $A_{ib}$ (jobs/places per destination).
      $C_{gh} = \sum_b G_{ghb} \cdot A_{ib} / B_{ib}$, where $B_{ib}$ is the reachable population of destination b (D5).
      This is a sum over destinations, so the result lives in the origin zones, just like the group shares:
      those are applied to the result.
    - citizens=True  (D7 / competition_on_citizens): `numerator` is $I_{ih}$ (residents per origin).
      $C_{gb} = \sum_h G_{ghb} \cdot s_{gh} I_{ih} / B_{ih}$, where $B_{ih}$ is the reach in destinations of origin h (D4).
      This is a sum over origins, so the result lives in the destination zones: the group shares $s_{gh}$ belong
      to the origins and have to be applied _before_ summing, and the matrix has to be transposed.

    Here $s_{gh} = I_{gh} / I_{ih}$ is the share of group g within its income class i, in origin zone h.
    """
    competition_total = np.zeros(len(numerator), dtype=utils.FLOAT_DTYPE)
    numerator_per_reach = numerator / np.where(reach > 0, reach, 1.0)

    # D6: cache the matrix vector products, this is much more memory friendly than caching the matrix itself.
    competition_vectors_cache = {}
    # D7: the group shares are applied per origin, so before the matrix vector product. Vectors that
    # share a weight matrix are summed first, so each matrix is applied only once.
    origin_vectors_by_weights = {}

    for i_group, group in enumerate(groups):
        income = utils.group_income_level(group)
        if income_group != income and income_group != "alle":
            continue

        # `distribution` is the distribution of the whole population over all groups, and here
        # we need the distribution within one income class.
        group_share = distribution_matrix[:, i_group] / np.where(income_shares > 0, income_shares, 1)

        weights, weight_key, electric_key = weight_matrix_request(
            single_weights, combined_weights, group, modality, motive, regime, part_of_day, income, ratio_electric
        )
        cache_key = (id(weights), weight_key, electric_key)

        if citizens:
            if cache_key not in origin_vectors_by_weights:
                origin_vectors_by_weights[cache_key] = (
                    (weights, weight_key, electric_key),
                    np.zeros_like(competition_total),
                )
            _, origin_vector = origin_vectors_by_weights[cache_key]
            origin_vector += numerator_per_reach * group_share
        else:
            if cache_key not in competition_vectors_cache:
                matrix = load_weight_matrix(weights, weight_key, electric_key, ratio_electric)
                competition_vectors_cache[cache_key] = matrix @ numerator_per_reach
            # aggregation to income-class level: sum over all groups in this income class.
            competition_total += competition_vectors_cache[cache_key] * group_share

    for (weights, weight_key, electric_key), origin_vector in origin_vectors_by_weights.values():
        matrix = load_weight_matrix(weights, weight_key, electric_key, ratio_electric)
        competition_total += matrix.T @ origin_vector

    return competition_total


def assemble_competition_outputs(config, competitions: DataSource, *, citizens: bool):
    project = config["project"]
    segs = SegsSource(config)
    population = segs.read(
        Path(project["motief"]["reizende populatie"]).name, scenario=project["verstedelijkingsscenario"]
    )
    destinations = segs.read(
        Path(project["motief"]["bestemmingsplaatsen"]).name, scenario=project["verstedelijkingsscenario"]
    )
    multiplier = population if citizens else destinations
    condition = destinations > 0 if citizens else population > 0
    prefix = "Pot" if citizens else "Ontpl"
    # The per mode variant ("conc") and the shared market variant ("concgedeeld").
    for vector_id, name in (
        (utils.INCOME_VECTOR_RESULT_ID, f"{prefix}_conc"),
        (utils.INCOME_VECTOR_SHARED_RESULT_ID, f"{prefix}_concgedeeld"),
    ):
        for key, values in assemble_income_tables(competitions, utils.INCOME_GROUPS, vector_id=vector_id):
            # Rename the per income group result for output
            competitions.set(replace(key, id=name), values)
            # D6/D7 regional aggregation weights each zone by jobs (Ontpl) or residents (Pot).
            # Store the per-zone numerator contribution; regional summation and division happen later.

            # Sections D6/D7 of the algorithm region result is a population/destination-weighted average of reachability
            # Store the per-zone numerator contribution here. Regional summation and division by total population could happen later.
            competitions.set(replace(key, id=f"{name}product"), np.where(condition, values * multiplier, 0))
