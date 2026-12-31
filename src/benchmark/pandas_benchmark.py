import os
import time

import numpy as np
import pandas as pd

from benchmark.common import COVID_CITIES_CSV, POPULATION_CSV, STATE_ABBREVIATIONS
from benchmark.timing import timeit_decorator


@timeit_decorator
def read_csv(file):
    return pd.read_csv(file)


@timeit_decorator
def write_csv(df, file):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    df.to_csv(file, index=False)


def join_with_population(covid_cities, population):
    population = population.copy()
    population['state'] = population['state'].replace(STATE_ABBREVIATIONS)
    covid_cities = covid_cities.copy()
    covid_cities['city'] = covid_cities['name']
    covid_cities['date'] = pd.to_datetime(covid_cities['date'], format='%Y-%m-%d')
    return covid_cities.merge(population, on=['city', 'state'], how='inner')


@timeit_decorator
def high_impact_cities(covid_cities, population):
    result = join_with_population(covid_cities, population)
    result['death_rate'] = result['deaths'] / result['population']
    result['7_day_avg_deaths'] = (
        result.groupby('state')['deaths']
        .rolling(window=7).mean().reset_index(0, drop=True)
    )
    return result.sort_values(by='death_rate', ascending=False)


@timeit_decorator
def transform_covid_data(covid_cities, population):
    result = join_with_population(covid_cities, population)
    result['death_rate'] = result['deaths'] / result['population']

    np.random.seed(42)
    result['confirmed'] = np.random.lognormal(mean=10, sigma=1.5, size=len(result)).astype(int)
    result['confirmed'] = result['confirmed'].clip(100, 500000)
    result['confirmed_pct_change'] = (
        result.groupby('city')['confirmed']
        .pct_change(periods=7)
        .fillna(0)
    )
    return result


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
