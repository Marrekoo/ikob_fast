# E2: Competition in a shared market (all modes compete for the same destinations)

> This page explains _why_ IKOB can compute competition in two ways, what the difference means, and how to read the results.
> It is written to be understood without prior knowledge of accessibility modelling.
> For the basic idea of competition, read [E: Berekening van concurrentie](./E-competition.md) first (in Dutch), or the short recap below.

## 1. The short version

IKOB computes the competition for destinations (D6) and for citizens (D7) in **two variants**. Both are written to the output.

| Variant             | Output name        | Question it answers                                                                                           |
| ------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------- |
| **Per mode**        | `…_conc_…`         | "In a world where _everybody_ travels by this mode, which zones are better or worse off than others?"        |
| **Shared market**   | `…_concgedeeld_…`  | "Given that _everybody_ competes for the same destinations with their best mode, how much of that can this mode deliver?" |

- In the **per mode** variant every mode lives in its own little world. The average over all zones is always the same (jobs per inhabitant), whatever the mode.
  That makes it good for comparing zones _within_ one mode. You can also compare the results of different modes as _hypothetical worlds_ ("how would this zone fare if everybody cycled, or if everybody drove?"),
  but you **cannot read them as how well a mode performs in the real region**, where people use a mix of modes and compete with each other.
- In the **shared market** variant there is one pool of competitors. A mode can only deliver a _part_ of what all modes together deliver, so a weak mode scores
  lower, as you would expect. You **can compare how well the modes perform next to each other** in the real, mixed region.
- For the combination of all modes (`Auto_OV_Fiets`) both variants are identical.

The rest of this page builds up to this step by step.

## 2. Background: three ideas

### 2.1 Hansen: count what you can reach, with a discount for distance

Suppose you live in zone $h$ and want to know how many jobs you can reach. The simplest idea is to add up the jobs $A_b$ of every zone $b$, but count
far-away zones less. This is Hansen's (1959) potential accessibility:

$$
H_h = \sum_{b} G_{hb} \, A_b
$$

$G_{hb}$ is the **weight** of travelling from $h$ to $b$: 1 for a trip within your own zone, close to 0 for a trip that is too long to be realistic. In IKOB this weight comes from a
_distance decay curve_ applied to the experienced travel time (see [D1](./D1-experienced-travel-time.md), [D2](./D2-single-weights.md)).
It differs per group of people and per mode.

Hansen's measure has a second weakness: its values have no fixed unit. They depend on the decay curve that was chosen, and add up to no known total.
Soukhov et al. (2025) therefore call it an _ordinal_ indicator: good for ranking zones, but not for saying "how many".

**The problem:** a job is not a bucket that everybody can empty. If a zone has 100 jobs and 10,000 people can reach it, Hansen still gives each of them the full 100 (discounted).
The same job is counted over and over, once for every person that can reach it. Hansen therefore ignores **competition**.

### 2.2 Shen: share every destination between the people who compete for it

Shen (1998) fixes this in two steps.

1. For every destination $b$, count its competitors: all people who can reach it, again discounted by the weight. This is the **potential** (or "demand") of the destination:

$$
P_b = \sum_{h} I_h \, G_{hb}
$$

    where $I_h$ is the number of inhabitants of zone $h$.

2. Divide the jobs by the competitors: $A_b / P_b$ is "jobs per competitor" at destination $b$. Now add this up over the destinations you can reach, with the same weights:

$$
C_h = \sum_{b} G_{hb} \, \frac{A_b}{P_b}
$$

This is the competition measure $C_h$ of D6. A destination with many jobs and few competitors adds a lot, a destination with few jobs and many competitors adds little.
D7 is the mirror image: the roles of residents and jobs are swapped, so the measure tells how well a destination zone can attract people compared to other destinations.

### 2.3 Wilson: gravity models and "constraints"

Wilson's gravity models describe flows between zones: the flow from $h$ to $b$ is larger when the origin is larger, the destination is larger, and the trip is shorter.
What matters here are the **constraints**:

- _Unconstrained_: nothing is guaranteed about the totals. Hansen is of this type.
- _Singly constrained_: every destination hands out exactly its own supply, and only the _shares_ differ per origin (larger, closer origins get more).
  Because every job is handed out exactly once, nothing is counted twice.
- _Doubly constrained_: both the supply of every destination _and_ the demand of every origin must add up.

Soukhov et al. ([2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC9858359), [2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12617948/)) set these constraints side by side as a _family of accessibility measures_:

| Member                | Guarantee                                              | In the 2025 paper                                |
| --------------------- | ------------------------------------------------------ | ------------------------------------------------ |
| Unconstrained         | none, values are only proportional                     | Hansen's measure (Eq. 19)                        |
| Total-constrained     | all zones together add up to the regional total        | Hansen, rescaled to the total (Eqs. 20–23)       |
| **Singly constrained**| **every destination hands out exactly its own supply** | **spatial availability; per inhabitant equal to the 2SFCA measure of Shen and of Luo & Wang (Eqs. 28–34)** |
| Doubly constrained    | supply of every destination _and_ demand of every origin | Wilson's production-attraction model (Eqs. 40–42) |

So Shen's measure is not just a convenient trick: it is the gravity model in which every job is handed out exactly once. The paper also notes that the doubly constrained member is rarely
suitable for accessibility. It needs the supply and the demand to be of the same kind and to add up to the same total (for example jobs per worker), which is not the case for IKOB's jobs and residents.

### 2.4 The sanity check: nothing is created or lost

Because every destination hands out exactly its own jobs, the competition measure has a very useful property. Multiply $C_h$ by the number of inhabitants $I_h$ and you get the
**number of jobs "allocated" to zone $h$**. Add this up over all zones and you get the total number of jobs:

$$
\sum_h I_h \, C_h = \sum_b A_b
\qquad\Longleftrightarrow\qquad
\frac{\sum_h I_h \, C_h}{\sum_h I_h} = \frac{\sum_b A_b}{\sum_h I_h}
$$

In words: **the population-weighted average of the competition equals the number of jobs per inhabitant of the whole region.** (Example E in the documentation has as many jobs as
inhabitants, so there the average is exactly 1.) If you compute a competition and this does not hold, something is wrong. IKOB's tests check exactly this
for every income class and mode, on real data and on small made-up regions. For D7 the same holds with jobs and inhabitants swapped.

### 2.5 How IKOB's measures map onto this family

- **D6** is the singly constrained measure for opportunities, per inhabitant (Eqs. 29–34 of the 2025 paper). Multiplying by the number of inhabitants gives the paper's $V_i^S$: the number of jobs allocated to zone $h$.
- **D7** is the mirror image, the singly constrained measure for population, "market availability" $M_j^S$ (Eqs. 35–39), per job. The paper relates this form to Wang's "facility crowdedness":
  the number of competing people per job of a destination.
- **Per mode** corresponds to how the paper treats different travel behaviours: its three decay curves are three separate scenarios, and in every one of them the whole supply (490 physicians) is allocated
  (the paper's Table 7).
- **Shared market** is **not** part of the paper. It is IKOB's extension to a region in which groups with different weights and different modes compete for the same jobs at the same time.
  It keeps the principle of the singly constrained model: every job is handed out exactly once, in proportion to the weighted number of competitors.

## 3. What IKOB adds: groups, modes, income classes

In IKOB people are divided into [groups](./A-group-defs.md) (car ownership, preference, income, …) and every group has its own weights $G^v_{ghb}$ for every mode $v$
(bike, car, public transport, and combinations). Two details matter here.

- **Combinations of modes use the best mode** ([D3](./D3-combined-weights.md)). For the combination "car or bike" the weight of a trip is the larger of the car weight and the bike weight:
  $G^{\text{all}}_{ghb} = \max_v G^v_{ghb}$. The combination of _all_ modes (`Auto_OV_Fiets`) is therefore the best a group can do between $h$ and $b$. Which modes a group
  may use at all follows from the [group definitions](./A-group-defs.md), for example a group without a car cannot choose the car.
- **Income classes compete separately.** Jobs are split over income classes, and a job for income class $i$ is only shared among the residents of income class $i$.
  IKOB does not model people taking jobs from a different class.

With these ingredients, the competition for income class $i$ and mode $v$ is computed per group $g$ and then added up with the share $s_{gh} = I_{gh} / I_{ih}$ of the group within the income class.

## 4. Variant 1: per mode (separate markets)

For mode $v$ the competitors of destination $b$ are counted _with the weights of that same mode_:

$$
P^{v}_{ib} = \sum_{h} \sum_{g \in i} I_{gh} \, G^{v}_{ghb}
\qquad
C^{v}_{gh} = \sum_{b} G^{v}_{ghb} \, \frac{A_{ib}}{P^{v}_{ib}}
$$

Every mode is thus its own closed market: it is as if the jobs only existed for the users of that mode. Because every market hands out all of its jobs, **every mode has the same average**,
$\sum A / \sum I$, whether the mode is excellent or hardly usable.

This is not wrong, it answers a specific question: _which zones are relatively well placed in a world where everybody used this mode?_ Comparing the same zone in different worlds is
meaningful in that sense, just as the 2025 paper compares its travel behaviour scenarios. The danger is in reading the numbers as the performance of that mode in the _real_ region, where people
use different modes and compete with each other. The next example shows why.

## 5. Variant 2: shared market

In the shared market all modes compete for the same jobs. The competitors of destination $b$ are counted using their best mode, for **every** mode $v$ alone:

$$
P^{\text{all}}_{ib} = \sum_{h} \sum_{g \in i} I_{gh} \, G^{\text{all}}_{ghb}
\qquad
C^{v,\text{shared}}_{gh} = \sum_{b} G^{v}_{ghb} \, \frac{A_{ib}}{P^{\text{all}}_{ib}}
$$

Only the weight in the numerator ($G^v$, the mode we are looking at) still depends on the mode. Everything that describes the competition ($P^{\text{all}}$) is the same for all modes.
For D7 the same applies: the reach $B_{ih}$ of an origin is the one of all modes together.

Useful properties (all checked by the tests):

1. **All modes together** ($v$ = `Auto_OV_Fiets`): $G^v = G^{\text{all}}$, so the shared market and the per mode variant are the same, and the average is $\sum A / \sum I$.
2. **Every other mode delivers a part of that.** Since $G^v \le G^{\text{all}}$ for every pair of zones (by construction of the maximum in D3), a single mode scores lower than (or equal to) all modes together in _every_ zone.
3. **The average of a mode is its share of the total**:

$$
\frac{\sum_h I_h \, C^{v,\text{shared}}_h}{\sum_h I_h}
= \frac{1}{\sum_h I_h} \sum_b A_b \, \frac{P^{v}_{b}}{P^{\text{all}}_{b}}
\;\le\; \frac{\sum_b A_b}{\sum_h I_h}
$$

    The ratio $P^{v}_b / P^{\text{all}}_b$ says how much of the competition for destination $b$ happens through mode $v$. A mode that few people can use, or that only works on short distances, has a low ratio.

### 5.1 A worked example

Take the three zones of example E: A, B and C with 10, 70 and 20 inhabitants, and 10, 70 and 20 jobs. People can travel by car or by bike (every group has both). The weights are:

| from → to | A–B | A–C | B–C | Remark                                              |
| --------- | :-: | :-: | :-: | --------------------------------------------------- |
| car       | 0.6 | 0.5 | 0.5 | A and B are close, parking and traffic make it less attractive |
| bike      | 0.8 | 0.05 | 0.05 | great between A and B, but C is too far to cycle   |
| best (all modes) | 0.8 | 0.5 | 0.5 | the larger of the two, as in D3             |

(Within a zone the weight is 1 for every mode, and the weights are the same in both directions.)

The number of weighted competitors per destination is

| Zone | $P^{\text{car}}$ | $P^{\text{bike}}$ | $P^{\text{all}}$ |
| ---- | :--------------: | :---------------: | :--------------: |
| A    | 62 | 67 | 76 |
| B    | 86 | 79 | 88 |
| C    | 60 | **24** | 60 |

For example $P^{\text{all}}_A = 10 \cdot 1 + 70 \cdot 0.8 + 20 \cdot 0.5 = 76$. Zone C has only $P^{\text{bike}}_C = 24$ competitors by bike (20 of them live in C itself).

The competition of the three zones (a value of 1 means "average", since there are as many jobs as inhabitants):

| Mode          | Variant         | Zone A | Zone B | Zone C | Average |
| ------------- | --------------- | :----: | :----: | :----: | :-----: |
| car           | per mode        | 0.816  | 1.077  | 0.821  | 1.000   |
| bike          | per mode        | 0.900  | 1.047  | **0.885** | 1.000 |
| all modes     | both            | 0.935  | 1.067  | 0.797  | 1.000   |
| car           | shared market   | 0.776  | 1.041  | 0.797  | 0.966   |
| bike          | shared market   | 0.785  | 0.917  | **0.380** | 0.797 |

Look at the bike in zone C:

- **Per mode** it scores 0.885, almost average. The reason is that people in C who cycle only compete with other cyclists, and there are hardly any cyclists nearby. Within the "bike world"
  zone C has its 20 jobs practically to itself, so it looks fine. But the bike cannot get you to the jobs in A and B at all!
- **Shared market** it scores 0.380. In the real world those 20 jobs are also wanted by people who come by car, and the bike cannot reach the other 80 jobs. Cycling from zone C is poor, and the number says so.

The shared market also tells you that in this region the car delivers 96.6% and the bike 79.7% of what all modes together deliver (the "Average" column), and the per mode variant
cannot show this because it fixes every average at 1.

(The same numbers come out of the code: the example is part of the unit tests, `test_shared_market_example_from_documentation`. As this example is symmetric and has as many jobs as inhabitants, D7 gives the same values as D6.)

### 5.2 Which one should I use?

| You want to…                                                                      | Use                  |
| --------------------------------------------------------------------------------- | -------------------- |
| compare zones within one mode (which neighbourhoods lose out when cycling?)       | either, per mode is the established one |
| compare how modes perform in the real, mixed region (is the car much better than public transport here?) | **shared market**    |
| a single headline competition number for the whole region                         | all modes (`Auto_OV_Fiets`), same in both |
| see what a scenario does (for example better public transport)                    | **shared market**: in the per mode variant the average of a mode is fixed, so an improvement of that mode cannot show up as a higher level |

## 6. Limitations and things to keep in mind

- **The numbers depend on the decay curves.** The values are in jobs per inhabitant, and multiplying by the number of inhabitants gives "allocated jobs" that add up to the real total
  for all modes together. But how those jobs are divided over the zones is a result of the weights, which come from decay curves and not from observed trips.
- **Modes overlap.** The share of the car and the share of public transport cannot be added to get the share of "car or public transport": people who can do both are counted in both.
  Use the combination (`Auto_OV`, `Auto_OV_Fiets`) for that.
- **"Best mode" is an assumption.** The shared market assumes every competitor uses their best mode for each trip, exactly as D3 does for combinations.
- **Income classes do not mix.** A shortage of jobs for one income class is not compensated by jobs of another class.
- **Zones without reach.** Where nobody can reach a destination (a potential of 0), the destination adds nothing; IKOB divides by 1 instead of by 0 so these zones result in 0 instead of an error.
- **Different from earlier results.** Versions of IKOB before this change mixed up the reach of D4 and D5, and combined the group shares with the wrong income distribution.
  Their competition results do not satisfy the sanity check of section 2.4 and should not be compared with the results of the current version.

## 7. Where to find it

**Output files** (in `resultaten/<motive>/<groups>/concurrentie/bestemmingen/<time-of-day>` and `…/inwoners/<time-of-day>`, see [OUTPUT.md](https://github.com/Stichting-CROW/ikob/blob/master/OUTPUT.md)):

| Per mode              | Shared market                | Contents                                                       |
| --------------------- | ---------------------------- | -------------------------------------------------------------- |
| `Ontpl_conc_<mode>`   | `Ontpl_concgedeeld_<mode>`   | competition on destinations, per zone and income class        |
| `Ontpl_conc_<income>` | `Ontpl_concgedeeld_<income>` | the same, per zone and mode                                    |
| `Ontpl_concproduct_…` | `Ontpl_concgedeeldproduct_…` | competition × number of residents (for regional averages)     |
| `Pot_conc_…`          | `Pot_concgedeeld_…`          | the same for the competition on citizens (D7), × number of jobs |

_gedeeld_ is Dutch for _shared_.

**Code:** `src/ikob/competition.py` (`competition`, `_competition_for_reach`, and the constant `SHARED_MARKET_MODALITY`). The per mode variant divides by the D4/D5 reach of the mode itself,
the shared market variant by that of `Auto_OV_Fiets`. No additional reach has to be computed.

**Tests:** `tests/unit/test_competition.py` (conservation on made-up regions, the example above) and `tests/e2e/test_end_to_end.py` (conservation and "a mode never exceeds all modes" on the Vlaanderen test project).

## 8. References

- Hansen, W. G. (1959). How accessibility shapes land use. _Journal of the American Institute of Planners_, 25(2), 73–76.
- Shen, Q. (1998). Location characteristics of inner-city neighborhoods and employment accessibility of low-wage workers. _Environment and Planning B_, 25(3), 345–365.
- Wilson, A. G. (1971). A family of spatial interaction models, and associated developments. _Environment and Planning A_, 3(1), 1–32.
- Soukhov, A., Páez, A., Higgins, C. D., & Mohamed, M. (2023). [Introducing spatial availability, a singly-constrained measure of competitive accessibility](https://pmc.ncbi.nlm.nih.gov/articles/PMC9858359). _PLOS ONE_, 18(1), e0278468.
- Soukhov, A., Pereira, R. H. M., Higgins, C. D., & Páez, A. (2025). [A family of accessibility measures derived from spatial interaction principles](https://pmc.ncbi.nlm.nih.gov/articles/PMC12617948/). _PLOS ONE_, 20(11), e0335951.
