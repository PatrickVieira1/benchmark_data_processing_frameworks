import os
import time

import numpy as np
import polars as pl

from benchmark.common import COVID_CITIES_CSV, POPULATION_CSV, STATE_ABBREVIATIONS
from benchmark.timing import timeit_decorator


@timeit_decorator
def read_csv(file):
    return pl.read_csv(file, schema_overrides={'health_region_code': pl.Utf8})


@timeit_decorator
def write_csv(df, file):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    df.write_csv(file)


def join_with_population(covid_cities, population):
    population = population.with_columns(
        pl.col('state').replace(STATE_ABBREVIATIONS).alias('state')
    )
    covid_cities = covid_cities.with_columns(
        pl.col('name').alias('city'),
        pl.col('date').str.to_datetime(format='%Y-%m-%d', strict=False),
    )
    return covid_cities.join(population, on=['city', 'state'], how='inner')


@timeit_decorator
def high_impact_cities(covid_cities, population):
    result = join_with_population(covid_cities, population)
    result = result.with_columns(
        (pl.col('deaths') / pl.col('population')).alias('death_rate'),
        pl.col('deaths').rolling_mean(window_size=7).over('state').alias('7_day_avg_deaths'),
    )
    return result.sort('death_rate', descending=True)


@timeit_decorator
def transform_covid_data(covid_cities, population):
    result = join_with_population(covid_cities, population)
    result = result.with_columns(
        (pl.col('deaths') / pl.col('population')).alias('death_rate')
    )

    np.random.seed(42)
    confirmed_random = np.random.lognormal(mean=10, sigma=1.5, size=result.height).astype(int)
    confirmed_random = np.clip(confirmed_random, 100, 500000)
    result = result.with_columns(pl.Series('confirmed', confirmed_random))
    result = result.with_columns(
        ((pl.col('confirmed') / pl.col('confirmed').shift(7)) - 1)
        .fill_null(0)
        .alias('confirmed_pct_change')
    )
    return result.sort('death_rate', descending=True)


def main():
    start_time = time.time()
    covid_cities = read_csv(COVID_CITIES_CSV)
    population = read_csv(POPULATION_CSV)

    high_impact = high_impact_cities(covid_cities, population)
    transformed = transform_covid_data(covid_cities, population)

    write_csv(high_impact, 'output/high_impact_cities.csv')
    write_csv(transformed, 'output/transform_covid_data.csv')
    print(f"Total execution time: {time.time() - start_time:.4f} seconds")


if __name__ == '__main__':
    main()
