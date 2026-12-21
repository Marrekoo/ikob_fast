import numpy as np
import pytest

from ikob import utils
from ikob.datasource import DataKey


@pytest.mark.parametrize(("ratio_electric"), ([0, 0.3, 1.0]))
def test_get_weight_matrix_auto_with_electric_ratio(ratio_electric):
    """Test that get_weight_matrix correctly blends fossil and electric car matrices."""
    from ikob.combined_weights import get_weight_matrix

    fossil_matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    electric_matrix = np.array([[10.0, 20.0], [30.0, 40.0]])

    class MockWeights:
        def get(self, key: DataKey):
            if key.fuel_kind == "fossiel":
                return fossil_matrix
            elif key.fuel_kind == "elektrisch":
                return electric_matrix
            return None

    single_weights = MockWeights()
    combined_weights = MockWeights()

    result = get_weight_matrix(
        single_weights,  # type: ignore
        combined_weights,  # type: ignore
        group="WelAuto_vkAuto_laag",
        modality="Auto",
        motive="werk",
        regime="Basis",
        part_of_day="Spits",
        income="laag",
        ratio_electric=ratio_electric,
    )

    expected = ratio_electric * electric_matrix + (1 - ratio_electric) * fossil_matrix
    np.testing.assert_array_equal(result, expected)


def test_get_weight_matrix_ov_modality():
    """Test that get_weight_matrix handles OV (public transport) correctly."""
    from ikob.combined_weights import get_weight_matrix

    single_matrix = np.array([[5, 6], [7, 8]])
    combined_matrix = np.array([[99, 100], [101, 102]])

    class MockSingleWeights:
        def get(self, key: DataKey):
            return single_matrix

    class MockCombinedWeights:
        def get(self, key: DataKey):
            return combined_matrix

    single_weights = MockSingleWeights()
    combined_weights = MockCombinedWeights()

    result = get_weight_matrix(
        single_weights,  # type: ignore
        combined_weights,  # type: ignore
        group="GeenAuto_vkOV_laag",
        modality="OV",
        motive="werk",
        regime="Basis",
        part_of_day="Spits",
        income="laag",
        ratio_electric=0.0,
    )
    # OV modality should use single_weights
    np.testing.assert_array_equal(result, single_matrix)


def test_get_weight_matrix_combined_modality():
    """Test that get_weight_matrix handles combined modalities correctly."""
    from ikob.combined_weights import get_weight_matrix

    single_matrix = np.array([[1, 2], [3, 4]])
    combined_matrix = np.array([[9, 10], [11, 12]])

    class MockSingleWeights:
        def get(self, key: DataKey):
            return single_matrix

    class MockCombinedWeights:
        def get(self, key: DataKey):
            return combined_matrix

    single_weights = MockSingleWeights()
    combined_weights = MockCombinedWeights()

    # Test with combined modality like AutoOV (car + public transport)
    result = get_weight_matrix(
        single_weights,  # type: ignore
        combined_weights,  # type: ignore
        group="WelAuto_vkOV_laag",
        modality="Auto_OV",
        motive="werk",
        regime="Basis",
        part_of_day="Spits",
        income="laag",
        ratio_electric=0.0,
    )
    # Combined modality should use combined_weights
    np.testing.assert_array_equal(result, combined_matrix)


# as defined in competition
modalities = ["Fiets", "Auto", "OV", "Auto_Fiets", "OV_Fiets", "Auto_OV", "Auto_OV_Fiets"]


@pytest.fixture(
    params=[
        np.array([[0.8, 0.15, 0.05], [0.2, 0.7, 0.1], [0.1, 0.2, 0.5]]),
        np.eye(3) * 0.8,
    ],
    ids=["complicated_matrix", "diagonal_matrix"],
)
def competition_input(request, monkeypatch, segs_capture):
    import ikob.competition as comp
    from ikob.datasource import DataKey

    weight_matrix = request.param
    # Prepare
    pod = "Restdag"
    motive = "werk or somethings else"
    regime = "Basis"

    citizens_income = np.array(
        [
            [100.0, 0.0, 0.0, 40.0],
            [100.0, 0.0, 0.0, 20.0],
            [80.0, 0.0, 0.0, 30.0],
        ]
    )
    jobs_income_reachable = np.array(
        [
            [50.0, 500.0, 0.0, 25.0],
            [25.0, 3.1415, 0.0, 50.0],
            [75.0, 75.0, 0, 150.0],
        ]
    )
    jobs_income_present = np.array(
        [
            [50.0, 50.0, 0, 100.0],
            [100.0, 100.0, 0, 200.0],
            [75.0, 75.0, 0, 150.0],
        ]
    )

    # Distribution matrix for target group: 3 zones × 60 columns (15 per income class).
    # The distribution over the groups should be inline with the actual working population.
    distribution_per_income = np.zeros((3, 15), dtype=float)
    distribution_per_income[0, 0] = 1.0
    distribution_per_income[1, 0] = 0.5
    distribution_per_income[1, 1] = 0.5
    distribution_per_income[2, 0] = 0.3
    distribution_per_income[2, 1] = 0.4
    distribution_per_income[2, 2] = 0.3

    distribution = np.zeros((3, 60), dtype=float)
    distribution[:, 0:15] = distribution_per_income * (1 / 4)
    distribution[:, 15:30] = distribution_per_income * (1 / 4)
    distribution[:, 45:60] = distribution_per_income * (1 / 2)

    segs_capture(
        {
            ("reizende populatie bestand", "2023"): citizens_income,
            ("bestemmingen bestand", "2023"): jobs_income_present,
            ("Verdeling_over_groepen", "2023"): distribution,
        }
    )

    monkeypatch.setattr(comp, "load_weight_matrix", lambda *args, **kwargs: weight_matrix)
    monkeypatch.setattr(comp.DataSource, "write_csv", lambda *args, **kwargs: None)

    class _Destinations:
        def get(self, _key: DataKey):
            # Reach of each zone to each zone
            return jobs_income_reachable[:, utils.INCOME_GROUPS.index(_key.income)]

    class _Weights:
        def get(self, _key):
            return weight_matrix

    which_groups = "alle groepen"
    config = {
        "__filename__": "pytest",
        "project": {
            "verstedelijkingsscenario": "2023",
            "beprijzingsregime": regime,
            "motief": {
                "naam": motive,
                "reizende populatie": "path/to/reizende populatie bestand",
                "bestemmingsplaatsen": "path/to/bestemmingen bestand",
            },
            "paden": {
                "output_directory": "out",
                "skims_directory": "skims",
                "segs_directory": "segs",
            },
        },
        "skims": {"dagsoort": [pod]},
        "verdeling": {"Percelektrisch": {"laag": 0.0, "middellaag": 0.0, "middelhoog": 0.0, "hoog": 0.0}},
        "geavanceerd": {"welke_groepen": [which_groups]},
    }

    return config, _Weights(), _Destinations(), weight_matrix, jobs_income_reachable, jobs_income_present


@pytest.mark.parametrize("selected_income", [None, "laag"], ids=["all-incomes", "single-income"])
@pytest.mark.parametrize("citizens", [True, False], ids=["citizens", "destinations"])
def test_competition_selected_income(competition_input, selected_income, citizens):
    from ikob.competition import competition

    config, weights, destinations, *_ = competition_input
    competitions = competition(
        config, weights, weights, destinations, citizens=citizens, selected_income=selected_income
    )

    incomes = {key.income for key in competitions.cache if key.id == utils.INCOME_VECTOR_RESULT_ID}
    assert incomes == ({selected_income} if selected_income is not None else set(utils.INCOME_GROUPS))


# Competition is a Shen-type competitive accessibility measure. Because the denominator counts _all_ competitors using the
# same weights, it conserves the total: the population-weighted mean of D6 equals the total number of destinations per
# inhabitant, and the destination-weighted mean of D7 equals the total number of inhabitants per destination.
# These tests run the actual chain D4 -> D5 -> D6/D7 on asymmetric, non-trivial input, which also catches mixing up
# the origin and destination index of the weights, or the D4 and D5 results.


SHARED = utils.INCOME_VECTOR_SHARED_RESULT_ID
ALL_MODES = "Auto_OV_Fiets"


class _Scenario:
    """A small region with consistent SEGS data, asymmetric weights and `population != destinations`."""

    n_zones = 4
    population = np.array(
        [
            [120.0, 80.0, 40.0, 10.0],
            [30.0, 60.0, 90.0, 50.0],
            [0.0, 0.0, 0.0, 0.0],  # no residents at all
            [70.0, 20.0, 110.0, 160.0],
        ]
    )
    destinations = np.array(
        [
            [10.0, 60.0, 30.0, 5.0],
            [200.0, 20.0, 0.0, 80.0],
            [40.0, 90.0, 120.0, 10.0],  # destinations without residents
            [0.0, 15.0, 25.0, 300.0],
        ]
    )

    def __init__(self):
        n_base_groups = 15
        rng = np.random.default_rng(42)
        # Different split of every income class over its 15 groups, per zone.
        split = rng.random((self.n_zones, 4, n_base_groups))
        split /= split.sum(axis=2, keepdims=True)
        total = self.population.sum(axis=1, keepdims=True)
        income_share = np.divide(self.population, total, out=np.zeros_like(self.population), where=total > 0)
        self.distribution = (split * income_share[:, :, None]).reshape(self.n_zones, 4 * n_base_groups)
        self._matrices = {}
        self._rng = np.random.default_rng(7)

    def matrix(self, key):
        # A different, asymmetric matrix per weight key, so that groups and modalities really differ.
        if str(key) not in self._matrices:
            self._matrices[str(key)] = self._rng.random((self.n_zones, self.n_zones)) * (1 - np.eye(self.n_zones) * 0.5)
        return self._matrices[str(key)]


class _WeightsStub:
    def get(self, key):
        return None


@pytest.fixture
def scenario(monkeypatch, segs_capture):
    import ikob.competition as comp
    import ikob.reachable_destinations as rd
    import ikob.reachable_population as rp

    # Use 64 bit floats so that conservation can be checked without float32 rounding errors.
    monkeypatch.setattr(utils, "FLOAT_DTYPE", np.float64)

    scenario = _Scenario()
    segs_capture(
        {
            ("population", "2023"): scenario.population,
            ("destinations", "2023"): scenario.destinations,
            ("Verdeling_over_groepen", "2023"): scenario.distribution,
        }
    )
    for module in (comp, rd, rp):
        monkeypatch.setattr(module, "load_weight_matrix", lambda weights, key, electric, ratio: scenario.matrix(key))
    monkeypatch.setattr(comp.DataSource, "write_csv", lambda *args, **kwargs: None)

    scenario.config = {
        "__filename__": "pytest",
        "project": {
            "verstedelijkingsscenario": "2023",
            "beprijzingsregime": "Basis",
            "welke_inkomensgroepen": list(utils.INCOME_GROUPS),
            "motief": {
                "naam": "werk",
                "reizende populatie": "path/population",
                "bestemmingsplaatsen": "path/destinations",
            },
            "paden": {"output_directory": "out", "skims_directory": "skims", "segs_directory": "segs"},
        },
        "skims": {"dagsoort": ["Restdag"]},
        "verdeling": {"Percelektrisch": dict.fromkeys(utils.INCOME_GROUPS, 0.0)},
        "geavanceerd": {"welke_groepen": ["alle groepen"]},
    }
    return scenario


def _competition_vector(competitions, scenario, subtopic, income, modality, vector_id=utils.INCOME_VECTOR_RESULT_ID):
    key = DataKey(
        id=vector_id,
        part_of_day="Restdag",
        subtopic=subtopic,
        income=income,
        motive="werk",
        modality=modality,
        group="alle groepen",
    )
    return competitions.get(key)


def _reach_ratio(reach, income, modality):
    """Reach using the modality as a fraction of the reach using all modes, zero where nothing is reachable."""
    part, total = _reach_vector(reach, income, modality), _reach_vector(reach, income, ALL_MODES)
    return np.divide(part, total, out=np.zeros_like(part), where=total > 0)


def _reach_vector(reach, income, modality):
    key = DataKey(
        utils.INCOME_VECTOR_RESULT_ID,
        part_of_day="Restdag",
        motive="werk",
        modality=modality,
        income=income,
        group="alle groepen",
    )
    return reach.get(key)


@pytest.mark.parametrize("modality", modalities)
@pytest.mark.parametrize("income_index", range(4))
def test_competition_on_destinations_conserves_destinations(scenario, modality, income_index):
    from ikob.competition import competition_on_destinations
    from ikob.reachable_population import calculate_reachable_population

    weights = _WeightsStub()
    reach = calculate_reachable_population(scenario.config, weights, weights)
    competitions = competition_on_destinations(scenario.config, weights, weights, reach)

    income = utils.INCOME_GROUPS[income_index]
    values = _competition_vector(competitions, scenario, "bestemmingen", income, modality)
    population = scenario.population[:, income_index]
    destinations = scenario.destinations[:, income_index]

    np.testing.assert_allclose((values * population).sum() / population.sum(), destinations.sum() / population.sum())


@pytest.mark.parametrize("modality", modalities)
@pytest.mark.parametrize("income_index", range(4))
def test_competition_on_citizens_conserves_population(scenario, modality, income_index):
    from ikob.competition import competition_on_citizens
    from ikob.reachable_destinations import calculate_reachable_destinations

    weights = _WeightsStub()
    reach = calculate_reachable_destinations(scenario.config, weights, weights)
    competitions = competition_on_citizens(scenario.config, weights, weights, reach)

    income = utils.INCOME_GROUPS[income_index]
    values = _competition_vector(competitions, scenario, "inwoners", income, modality)
    population = scenario.population[:, income_index]
    destinations = scenario.destinations[:, income_index]

    np.testing.assert_allclose(
        (values * destinations).sum() / destinations.sum(), population.sum() / destinations.sum()
    )


@pytest.mark.parametrize("citizens", [False, True], ids=["destinations", "citizens"])
def test_competition_swapped_reach_breaks_conservation(scenario, citizens):
    """Guards the wiring: D6 needs the D5 reach and D7 the D4 reach, not the other way around."""
    from ikob.competition import competition
    from ikob.reachable_destinations import calculate_reachable_destinations
    from ikob.reachable_population import calculate_reachable_population

    weights = _WeightsStub()
    wrong_reach = (
        calculate_reachable_destinations(scenario.config, weights, weights)
        if not citizens
        else calculate_reachable_population(scenario.config, weights, weights)
    )
    competitions = competition(scenario.config, weights, weights, wrong_reach, citizens=citizens)

    values = _competition_vector(competitions, scenario, "inwoners" if citizens else "bestemmingen", "laag", "Auto")
    if citizens:
        weight, expected = (
            scenario.destinations[:, 0],
            scenario.population[:, 0].sum() / scenario.destinations[:, 0].sum(),
        )
    else:
        weight, expected = (
            scenario.population[:, 0],
            scenario.destinations[:, 0].sum() / scenario.population[:, 0].sum(),
        )
    assert not np.isclose((values * weight).sum() / weight.sum(), expected)


def test_competition_example_from_documentation(monkeypatch, segs_capture):
    """Example E of the documentation: three zones where population equals the destinations."""
    import ikob.competition as comp

    monkeypatch.setattr(utils, "FLOAT_DTYPE", np.float64)

    people = np.array([10.0, 70.0, 20.0])
    weights = np.full((3, 3), 0.5)
    np.fill_diagonal(weights, 1.0)
    distribution = np.zeros((3, 60))
    distribution[:, 0] = 0.25  # one group in every income class, so the weights of that group are used
    distribution[:, 15] = 0.25
    distribution[:, 30] = 0.25
    distribution[:, 45] = 0.25
    segs_capture(
        {
            ("population", "2023"): np.tile(people[:, None], (1, 4)),
            ("destinations", "2023"): np.tile(people[:, None], (1, 4)),
            ("Verdeling_over_groepen", "2023"): distribution,
        }
    )
    monkeypatch.setattr(comp, "load_weight_matrix", lambda *args, **kwargs: weights)
    monkeypatch.setattr(comp.DataSource, "write_csv", lambda *args, **kwargs: None)

    class _Reach:
        # Number of residents reaching a zone: 10 * 1 + 70 * 0.5 + 20 * 0.5 = 55, etc.
        def get(self, key):
            return weights.T @ people

    config = {
        "__filename__": "pytest",
        "project": {
            "verstedelijkingsscenario": "2023",
            "beprijzingsregime": "Basis",
            "motief": {"naam": "werk", "reizende populatie": "p/population", "bestemmingsplaatsen": "p/destinations"},
            "paden": {"output_directory": "out", "skims_directory": "skims", "segs_directory": "segs"},
        },
        "skims": {"dagsoort": ["Restdag"]},
        "verdeling": {"Percelektrisch": dict.fromkeys(utils.INCOME_GROUPS, 0.0)},
        "geavanceerd": {"welke_groepen": ["alle groepen"]},
    }
    competitions = comp.competition_on_destinations(config, None, None, _Reach(), selected_income="laag")

    key = DataKey(
        id=utils.INCOME_VECTOR_RESULT_ID,
        part_of_day="Restdag",
        subtopic="bestemmingen",
        income="laag",
        motive="werk",
        modality="Auto",
        group="alle groepen",
    )
    expected = [10 / 55 + 35 / 85 + 10 / 60, 5 / 55 + 70 / 85 + 10 / 60, 5 / 55 + 35 / 85 + 20 / 60]
    np.testing.assert_allclose(competitions.get(key), expected)


# Shared market variant: every modality divides by the reach of the combination of all modes. Then
# - the combination of all modes conserves the total, just like in the per mode variant,
# - for any other modality the result is the part of that total that can be reached using that modality.


@pytest.mark.parametrize("income_index", range(4))
def test_shared_market_of_all_modes_equals_per_mode_and_conserves(scenario, income_index):
    from ikob.competition import competition_on_citizens, competition_on_destinations
    from ikob.reachable_destinations import calculate_reachable_destinations
    from ikob.reachable_population import calculate_reachable_population

    weights = _WeightsStub()
    income = utils.INCOME_GROUPS[income_index]
    on_destinations = competition_on_destinations(
        scenario.config, weights, weights, calculate_reachable_population(scenario.config, weights, weights)
    )
    on_citizens = competition_on_citizens(
        scenario.config, weights, weights, calculate_reachable_destinations(scenario.config, weights, weights)
    )
    population = scenario.population[:, income_index]
    destinations = scenario.destinations[:, income_index]

    for competitions, subtopic, weight, expected in (
        (on_destinations, "bestemmingen", population, destinations.sum() / population.sum()),
        (on_citizens, "inwoners", destinations, population.sum() / destinations.sum()),
    ):
        shared = _competition_vector(competitions, scenario, subtopic, income, ALL_MODES, SHARED)
        per_mode = _competition_vector(competitions, scenario, subtopic, income, ALL_MODES)
        np.testing.assert_allclose(shared, per_mode)
        np.testing.assert_allclose((shared * weight).sum() / weight.sum(), expected)


@pytest.mark.parametrize("modality", modalities)
@pytest.mark.parametrize("income_index", range(4))
def test_shared_market_is_part_of_the_total(scenario, modality, income_index):
    """With a shared market the mean of a modality is the share of the total that is reached using that modality.

    On destinations: sum_b A_b * P_b(modality) / P_b(all modes), with P_b the reachable population of destination b.
    On citizens:     sum_h I_h * B_h(modality) / B_h(all modes), with B_h the reachable destinations from origin h.
    """
    from ikob.competition import competition_on_citizens, competition_on_destinations
    from ikob.reachable_destinations import calculate_reachable_destinations
    from ikob.reachable_population import calculate_reachable_population

    weights = _WeightsStub()
    income = utils.INCOME_GROUPS[income_index]
    population = scenario.population[:, income_index]
    destinations = scenario.destinations[:, income_index]

    reachable_population = calculate_reachable_population(scenario.config, weights, weights)
    on_destinations = competition_on_destinations(scenario.config, weights, weights, reachable_population)
    values = _competition_vector(on_destinations, scenario, "bestemmingen", income, modality, SHARED)
    ratio = _reach_ratio(reachable_population, income, modality)
    np.testing.assert_allclose(
        (values * population).sum() / population.sum(), (destinations * ratio).sum() / population.sum()
    )

    reachable_destinations = calculate_reachable_destinations(scenario.config, weights, weights)
    on_citizens = competition_on_citizens(scenario.config, weights, weights, reachable_destinations)
    values = _competition_vector(on_citizens, scenario, "inwoners", income, modality, SHARED)
    ratio = _reach_ratio(reachable_destinations, income, modality)
    np.testing.assert_allclose(
        (values * destinations).sum() / destinations.sum(), (population * ratio).sum() / destinations.sum()
    )


def test_shared_market_outputs_are_assembled(scenario):
    from ikob.competition import competition_on_destinations
    from ikob.reachable_population import calculate_reachable_population

    weights = _WeightsStub()
    reach = calculate_reachable_population(scenario.config, weights, weights)
    competitions = competition_on_destinations(scenario.config, weights, weights, reach)

    ids = {key.id for key in competitions.cache}
    assert {"Ontpl_conc", "Ontpl_concproduct", "Ontpl_concgedeeld", "Ontpl_concgedeeldproduct"} <= ids
    tables = {(key.id, key.modality, key.income): values for key, values in competitions.cache.items()}
    # Per modality a table with a column for every income class, per income class a column for every modality.
    assert tables["Ontpl_concgedeeld", "Auto", ""].shape == (scenario.n_zones, 4)
    assert tables["Ontpl_concgedeeld", "", "laag"].shape == (scenario.n_zones, len(modalities))


@pytest.fixture
def two_mode_example(monkeypatch, segs_capture):
    """The worked example of docs section E2: three zones, one group per income class, a car and a bike."""
    import ikob.competition as comp

    monkeypatch.setattr(utils, "FLOAT_DTYPE", np.float64)
    people = np.array([10.0, 70.0, 20.0])
    car = np.array([[1, 0.6, 0.5], [0.6, 1, 0.5], [0.5, 0.5, 1]])
    bike = np.array([[1, 0.8, 0.05], [0.8, 1, 0.05], [0.05, 0.05, 1]])
    matrices = {"Auto": car, "Fiets": bike}

    def matrix(modality):
        # Every combination of modes uses the best weight of the modes per origin-destination pair.
        return matrices.get(modality, np.maximum(car, bike))

    distribution = np.zeros((3, 60))
    for first_group_of_income in (0, 15, 30, 45):
        distribution[:, first_group_of_income] = 0.25
    segs_capture(
        {
            ("population", "2023"): np.tile(people[:, None], (1, 4)),
            ("destinations", "2023"): np.tile(people[:, None], (1, 4)),
            ("Verdeling_over_groepen", "2023"): distribution,
        }
    )
    # The 'weight key' is just the modality here.
    monkeypatch.setattr(comp, "weight_matrix_request", lambda s, c, group, modality, *args: (None, modality, None))
    monkeypatch.setattr(comp, "load_weight_matrix", lambda weights, key, electric, ratio: matrix(key))
    monkeypatch.setattr(comp.DataSource, "write_csv", lambda *args, **kwargs: None)

    class _Reach:
        def __init__(self, vector):
            self.vector = vector

        def get(self, key):
            return self.vector(matrix(key.modality))

    config = {
        "__filename__": "pytest",
        "project": {
            "verstedelijkingsscenario": "2023",
            "beprijzingsregime": "Basis",
            "motief": {"naam": "werk", "reizende populatie": "p/population", "bestemmingsplaatsen": "p/destinations"},
            "paden": {"output_directory": "out", "skims_directory": "skims", "segs_directory": "segs"},
        },
        "skims": {"dagsoort": ["Restdag"]},
        "verdeling": {"Percelektrisch": dict.fromkeys(utils.INCOME_GROUPS, 0.0)},
        "geavanceerd": {"welke_groepen": ["alle groepen"]},
    }
    # D5: the residents that can reach every zone. D4: the destinations that can be reached from every zone.
    return config, people, _Reach(lambda m: m.T @ people), _Reach(lambda m: m @ people)


@pytest.mark.parametrize("citizens", [False, True], ids=["destinations", "citizens"])
def test_shared_market_example_from_documentation(two_mode_example, citizens):
    from ikob.competition import competition

    config, people, reach_on_destinations, reach_on_citizens = two_mode_example
    competitions = competition(
        config, None, None, reach_on_citizens if citizens else reach_on_destinations, citizens=citizens
    )
    subtopic = "inwoners" if citizens else "bestemmingen"

    def vector(modality, vector_id):
        return _competition_vector(competitions, None, subtopic, "laag", modality, vector_id)

    per_mode, shared = utils.INCOME_VECTOR_RESULT_ID, SHARED
    # The example is symmetric and has as many destinations as residents, so D6 and D7 give the same numbers.
    # Separate markets: every mode is on its own average of 1, also the bike that hardly reaches zone C.
    np.testing.assert_allclose(vector("Auto", per_mode), [0.816, 1.077, 0.821], atol=5e-4)
    np.testing.assert_allclose(vector("Fiets", per_mode), [0.900, 1.047, 0.885], atol=5e-4)
    # Shared market: the combination of all modes is unchanged, a single mode is a part of it.
    np.testing.assert_allclose(vector("Auto_OV_Fiets", shared), [0.935, 1.067, 0.797], atol=5e-4)
    np.testing.assert_allclose(vector("Auto", shared), [0.776, 1.041, 0.797], atol=5e-4)
    np.testing.assert_allclose(vector("Fiets", shared), [0.785, 0.917, 0.380], atol=5e-4)
    for modality, mean in (("Auto", 0.966), ("Fiets", 0.797), ("Auto_OV_Fiets", 1.0)):
        np.testing.assert_allclose((vector(modality, shared) * people).sum() / people.sum(), mean, atol=5e-4)
