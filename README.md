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

- `src/pandas_benchmark.py`: the pandas version
- `src/polars_benchmark.py`: the Polars version
- `src/timeit_decorator.py`: timing decorator shared by both

## How to run

The CSVs are not in the repo (they were local files, `data/brazil_covid19_cities.csv` and `data/brazil_population_2019.csv`). Drop files with those names in a `data/` folder, then:

```bash
pip install -r requirements.txt
cd src
python pandas_benchmark.py
python polars_benchmark.py
```

## What I took from it

Polars wins most steps, especially reading CSVs and joins, and the gap grows with file size. Pandas is still fine for small data and quicker to write when the logic gets messy. The interesting part was not the winner, it was seeing which operations dominate the runtime. Usually it is IO and joins, not the math.
