# Benchmark: pandas vs Polars

This was my final project for the MBA in Data Engineering at UFRJ (Escola Politécnica). It got grade A.

Same workload, two frameworks, timed step by step. I wrote this to answer a practical question: for the kind of transformations I do every day, how much does the framework actually matter?

## The workload

Both scripts do the exact same thing on Brazilian COVID-19 data by city, joined with 2019 population data:

1. Read two CSVs
2. Normalize state names to abbreviations and join cities with population
3. Compute death rate per city
4. 7-day rolling average of deaths per state
5. Sort by death rate
6. A second transformation with mortality rate and a confirmed cases simulation
7. Write the result back to CSV

Every step is wrapped in a small `timeit` decorator (`src/timeit_decorator.py`) that prints how long that step took and in which file, so the comparison is per operation, not just total runtime.

## Files

```
src/benchmark/
    common.py             shared constants (state mapping, file paths)
    timing.py             timing decorator shared by both scripts
    pandas_benchmark.py   the pandas version
    polars_benchmark.py   the Polars version
tests/                    unit tests for the shared pieces
assets/                   charts from the MBA defense
```

## How to run

The CSVs are not in the repo (they were local files, `data/brazil_covid19_cities.csv` and `data/brazil_population_2019.csv`). Drop files with those names in a `data/` folder, then:

```bash
pip install -e ".[dev]"
make run-pandas
make run-polars
make test
```

## Results

Dataset: COVID-19 Brazil from Kaggle, about 1.5M rows, 101 MB on disk. Each test ran 5 times, numbers below are the mean. The full study also included AWS Glue, which is not in this repo.

| Framework | Transformation 1 | Transformation 2 |
|---|---|---|
| Polars | 0.43s | 0.62s |
| AWS Glue | 7.54s | 6.27s |
| Pandas | 11.84s | 11.11s |

![Transformation 1 times](assets/results-transformation-1.png)

![Transformation 2 times](assets/results-transformation-2.png)

![Cost per run](assets/cost-per-run.png)

Charts from my MBA defense slides.

Polars was up to 25x faster than Pandas and 15x faster than AWS Glue on this volume, and the cost analysis put it at roughly 18x cheaper per run than Pandas and 150x cheaper than Glue. The Pandas bottleneck was writing the CSV back, 8.47s of the 11.84s total. Glue suffered from Spark startup overhead, which only pays off at much larger volumes.

## What I took from it

Polars wins most steps, especially reading CSVs and joins, and the gap grows with file size. Pandas is still fine for small data and quicker to write when the logic gets messy. The interesting part was not the winner, it was seeing which operations dominate the runtime. Usually it is IO and joins, not the math.
