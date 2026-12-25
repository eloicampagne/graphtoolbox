import warnings
import numpy as np
import pandas as pd
from typing import Any, Optional

def extract_dataframe(df: pd.DataFrame, day_inf: Optional[str] = None, day_sup: Optional[str] = None) -> pd.DataFrame:
    """
    Extracts a subset of a DataFrame based on a date range.

    This function filters the rows of the input DataFrame `df` to include only those
    within the specified date range `[day_inf, day_sup)`. The date column in the DataFrame
    must be named 'date' and should be in the 'YYYY-MM-DD' format.

    Args:
        df (pd.DataFrame): The input DataFrame with a 'date' column.
        day_inf (str, optional): The start date of the range (inclusive) in 'YYYY-MM-DD' format.
            If None, it defaults to the earliest date in the DataFrame.
        day_sup (str, optional): The end date of the range (exclusive) in 'YYYY-MM-DD' format.
            If None, it defaults to the latest date in the DataFrame.

    Returns:
        pd.DataFrame: A new DataFrame containing only the rows within the specified date range.
    """
    assert 'date' in df.columns, "Column 'date' is not in the DataFrame!"
    dates = df['date'].to_numpy()
    if day_inf is None:
        day_inf = dates[0]
    if day_sup is None:
        day_sup = dates[-1] + (dates[1] - dates[0])
    # Only the selected rows are copied, once: copying the whole frame first, then reset_index,
    # each made another copy.
    mask = (df['date'] >= day_inf) & (df['date'] < day_sup)
    new_df = df[mask]
    new_df.index = pd.RangeIndex(len(new_df))
    return new_df

def create_variable(df: pd.DataFrame, var_name: str, val: np.ndarray) -> pd.DataFrame:
    """
    Adds a new column to a DataFrame with specified values.

    This function creates a new column in the input DataFrame `df` with the name `var_name`
    and populates it with the values provided in the `val` array. The length of the `val`
    array must match the number of rows in the DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame to which the new column will be added.
        var_name (str): The name of the new column to be created.
        val (np.ndarray): A NumPy array containing the values to be added to the new column.
            The length of this array must match the number of rows in the DataFrame.

    Returns:
        pd.DataFrame: A new DataFrame with the additional column `var_name` containing the values from `val`.
    """
    assert len(df) == len(val), 'DataFrame and variables lengths do not match!'
    new_df = df.copy()
    new_df[var_name] = val
    return new_df

def sub_df(df: pd.DataFrame, var_name: str, val: Any) -> pd.DataFrame:
    """
    Filters a DataFrame to include only rows where a specified column matches a given value.

    This function creates a new DataFrame containing only the rows from the input DataFrame `df`
    where the values in the column `var_name` are equal to `val`.

    Args:
        df (pd.DataFrame): The input DataFrame to be filtered.
        var_name (str): The name of the column to be filtered on.
        val (Any): The value that the column `var_name` should match to be included in the output DataFrame.

    Returns:
        pd.DataFrame: A new DataFrame containing only the rows where `df[var_name]` equals `val`.
    """
    assert var_name in df.columns, f"Column '{var_name}' is not in the DataFrame!"
    new_df = df.copy()
    new_df = new_df[new_df[var_name] == val].reset_index(drop=True)
    return new_df

def dummy_categories(df: pd.DataFrame, var_names: np.ndarray) -> dict:
    """
    Sorted categories of each categorical variable, to encode several frames alike.

    Args:
        df (pd.DataFrame): The reference frame, usually the training split.
        var_names (np.ndarray): The categorical columns.

    Returns:
        dict: Column name -> index of its categories.
    """
    return {v: pd.Categorical(df[v]).categories for v in var_names}

def extract_dummies(df: pd.DataFrame, var_names: np.ndarray, inplace: bool = False,
                    categories: dict = None) -> pd.DataFrame:
    """
    Converts specified categorical variables in a DataFrame to dummy/indicator variables.

    Args:
        df (pd.DataFrame): The input DataFrame containing the data.
        var_names (np.ndarray): An array of column names to be converted to dummy variables.
        inplace (bool): Add the dummies to `df` and delete `var_names` from it, without copying
            the other columns. For a frame the caller owns (DataClass passes its own splits).
        categories (dict): Sorted categories of each variable, as `dummy_categories` returns them.
            Every frame then gets the same columns, and a value outside the categories is coded
            by zeros. By default the categories are those of `df`.

    Returns:
        pd.DataFrame: A DataFrame with the original columns, except `var_names`, followed by the
        dummy variables (`df` itself when `inplace`).
    """
    assert all(var_name in df.columns for var_name in var_names), "One or more column names in var_names are not in the DataFrame!"
    def encode(var_name):
        values = df[var_name]
        if categories is not None:
            known = categories[var_name]
            unseen = values[values.notna() & ~values.isin(known)].unique()
            if len(unseen):
                warnings.warn(f"'{var_name}' takes values absent from the reference split, coded by zeros: "
                              f"{list(unseen)[:5]}")
            values = pd.Series(pd.Categorical(values, categories=known), index=df.index)
        return pd.get_dummies(values, prefix=var_name, drop_first=True, dtype=float)

    dummies = [encode(var_name) for var_name in var_names]
    if inplace:
        for d in dummies:
            for col in d.columns:
                df[col] = d[col]
        for var_name in var_names:
            del df[var_name]
        return df
    # Same columns and order as before (kept columns, then dummies), built with a single copy.
    return pd.concat([df.drop(columns=var_names)] + dummies, axis=1)


def _naive_times(dates) -> pd.DatetimeIndex:
    """Dates as timestamps without time zone (converted to UTC when they have one)."""
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(dates)), utc=True)).tz_localize(None)


def time_steps(dates) -> tuple:
    """
    Sorted distinct dates, and the positions where the step to the previous date is irregular.

    A calendar frequency that pandas recognizes (hours, business days, months...) is regular.
    Otherwise the regular step is the most frequent one.

    Args:
        dates: The dates, as strings or timestamps, with or without repetitions.

    Returns:
        tuple: (DatetimeIndex of the distinct dates, integer array of positions in it).
    """
    times = _naive_times(pd.unique(pd.Series(dates))).unique().sort_values()
    if len(times) < 3 or pd.infer_freq(times) is not None:
        return times, np.array([], dtype=int)
    steps = np.diff(times.to_numpy())
    values, counts = np.unique(steps, return_counts=True)
    return times, np.flatnonzero(steps != values[counts.argmax()]) + 1


def warn_irregular_lags(df: pd.DataFrame, node_var: str) -> None:
    """
    Warn when a lag, which is a shift in rows within a node, is not a shift in time.

    Args:
        df (pd.DataFrame): The frame the lags are computed on, all splits together.
        node_var (str): The column of the nodes.
    """
    problems = []
    twice = int(df.duplicated([node_var, 'date']).sum())
    if twice:
        problems.append(f"{twice} repeated (node, date) rows")
    times, irregular = time_steps(df['date'])
    if len(irregular):
        problems.append(f"{len(irregular)} irregular time steps, the first between {times[irregular[0] - 1]} "
                        f"and {times[irregular[0]]}")
    known = df[[node_var, 'date']].drop_duplicates().groupby(node_var).size()
    short = list(known.index[known < len(times)])
    if short:
        problems.append(f"dates missing for the nodes {short[:5]}{'...' if len(short) > 5 else ''}")
    if problems:
        warnings.warn("The lags are shifts in rows, and the rows are not regular in time: "
                      + "; ".join(problems) + ". The lags that cross these rows are not the ones requested.",
                      UserWarning, stacklevel=3)
