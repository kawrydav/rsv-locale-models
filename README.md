# RSV forecasts for US states

Weekly forecasts of RSV hospital admissions, and of the share of ER visits that are for RSV, for the [CDC RSV Forecast Hub](https://github.com/CDCgov/rsv-forecast-hub): every state, DC, Puerto
Rico and the US, for the current week and the next three, as 23 quantiles. Model name: `kawrydav-rsv26`. It is a sister of
[covid-locale-models](https://github.com/kawrydav/covid-locale-models) and [flusight-locale-models](https://github.com/kawrydav/flusight-locale-models).

**Status:** new. First forecast planned for the reference date 2027-01-02.

## How the forecast works

1. **Data.** The hub's own data file: weekly admissions (NHSN) and the share of ER visits that are for RSV (NSSP), with every past release.
   Admissions are used from November 9, 2024, when all hospitals had to report; earlier numbers are partial.
2. **The newest week.** The first number for a week is usually too low, because some hospitals report late. The CDC publishes how many have
   reported and how many beds they have, so each number is multiplied by usual beds / beds reporting, also for the week before
   (`hospitals.py`; past counts in `hospitals-reporting.csv`, from the copies of CDC's public domain NHSN data kept by Carnegie Mellon's Delphi
   group). Without those counts, the typical past revision is used (`corrections.py`). The newest ER visit shares are
   raised by their typical past revision too (`er_revisions.py`), as no counts exist for them.
3. **Two models** predict how much admissions will grow (on the log scale), from recent growth of admissions and ER visits in the state and the
   country, their level, and the time of year (`model.py`):
   - a **ridge regression** that learns weights from all places together; each place then moves away from them only as far as its own past supports;
   - **quantile trees** (LightGBM), one set per quantile, trained on all places together. They also see the weeks around Thanksgiving and Christmas.
4. **The average** of the two, quantile by quantile, is the forecast.
5. **ER visits** (`er_share.py`; optional for the hub): the same kind of average predicts the growth of the ER share from its own past alone
   (since October 2022). States without a newest ER number are left out.

- **Neural network** (`network.py`, since December 29, 2026): half of the forecast (not for US admissions, where it did worse in the past year), for admissions and ER visits; the models above are the
  other half. A small network that first learns from all three viruses' admissions or ER visits (and flu seasons since 2010) and then from RSV alone. Error against
  the models without it, past year (every second week, log scale): states -2%; ER visits -5%, US ER visits -5%. If PyTorch or the other viruses' data is missing, the forecast is made without it and the job reports it.

We also tried learning from older or foreign data: ER visits since 2022, CDC's RSV-NET since 2018, US and Canadian lab tests, and clinic reports from
Japan. With only a few months of admissions this helped a lot; once a full year was available, it made the forecasts worse, so none of it is used.

## Sample paths

Along with the ranges, the hub gets 200 possible futures for each place and target (`paths.py`, settings under `[paths]`). Each week's 200 values are read off that week's
range, so they hold the same forecast. How the weeks go together was learned from where the real numbers fell in our past forecasts' ranges: six
correlations each for the states and the US (a Gaussian copula). The paths are added when the forecast is sent and not saved here; the same
forecast always gives the same paths. `python -m localersv score` also compares them with other teams' paths: the whole path (energy score), the
total, the highest week, and the differences between weeks (variogram score).

## No ready-made forecasting models

We decided on December 29, 2026 not to use pretrained, general-purpose forecasting models such as Amazon's Chronos. Anyone can run those as they
are. These forecasts are meant to come from our own choice and combination of data, clues, corrections and models, all trained here on data about
respiratory viruses. Standard building blocks such as regression, LightGBM and PyTorch are used, but nothing that arrives already trained.

## How good it is

Backtest using the data as released at each deadline, December 20, 2025 to December 19, 2026. Error (weighted interval score) relative to the hub's
baseline, lower is better: **0.56** on the log scale and **0.56** on patient counts (hub ensemble: 0.62 and 0.73). For fall 2026 alone: 0.54 and 0.37
(ensemble 0.54 and 0.37).

ER visit share, same period: **0.50** (log) and **0.65** (hub ensemble: 0.58 and 0.83); for August to December 2026 0.42 and 0.51 (ensemble 0.38
and 0.47).

Expect live results to be worse: this is a backtest, and this version was chosen by looking at that year. The ranges are a little too narrow (the 95%
range held the outcome 91% of the time).

## Use

Needs Python 3.11 or newer.

    pip install -e ".[dev]"
    python -m localersv update       # download the latest data
    python -m localersv forecast     # write this week's file to forecasts/
    python -m localersv score        # provisional score of the newest round against all other teams (or: score 2026-12-26)
    pytest                           # run the tests

## Weekly forecasts

Every Wednesday, GitHub runs `python -m localersv weekly` a few times (`.github/workflows/weekly.yml`). Once the new data is out it saves a forecast to
`forecasts/`, which is never changed afterwards, and sends it to the hub as a pull request from the fork named in `settings.toml`, before the 11 PM
Eastern deadline. This needs a GitHub token with `public_repo` access, saved as the repository secret `RSV_PR_TOKEN`. When the hub moves a deadline,
list it under `[deadlines]` in `settings.toml` and add runs on that day to the workflow.

**How each forecast was made** is kept in `forecasts/records/`, one file per forecast (`localersv/record.py`, since December 29, 2026): the version of the code,
all settings, the software versions, fingerprints (SHA-256) of the forecast and of the downloaded inputs, and what the job printed, such as whether
the neural network was used. The inputs themselves are not copied there.

## Data and license

- **Data:** the RSV Forecast Hub's target data (CDC's NHSN and NSSP), US federal data in the public domain, downloaded at each run and not stored here.
- **Forecasts** in `forecasts/` and those sent to the hub are released under CC-BY-4.0.
- **Code:** Copyright (C) 2026 kawrydav. Free software under the GNU General Public License, version 3 or (at your option) any later version, with no
  warranty. See [LICENSE](LICENSE).
