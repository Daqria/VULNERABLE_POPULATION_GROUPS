import pandas as pd
import numpy as np
import re
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

import plotly.graph_objs as go
import plotly.express as px
from sklearn import preprocessing
from sklearn.preprocessing import FunctionTransformer

from sklearn.pipeline import Pipeline



# Данная функция предназначена для изменения формата таблиц
def change_cols_dif_years(df, prefix, start_year, end_year, cols_to_drop:list=None, indexes_to_drop:list=None):
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)
    if indexes_to_drop:
        df.drop(indexes_to_drop, inplace=True)
    old_columns = df.columns
    new_columns = list(range(start_year, end_year+1))
    new_columns = [prefix+str(i) for i in new_columns]
    new_columns.insert(0, 'region')
    dict_to_rename = {k:v for k, v in zip(old_columns, new_columns)}
    df = df.rename(columns=dict_to_rename)
    return df




LAT2CYR = str.maketrans('ABCEHKMOPTXYaceopxy', 'АВСЕНКМОРТХУасеорху')

ALIASES = {
    'саха-якутия': 'саха',
    'ханты-мансийский-югра': 'ханты-мансийский',
    'чувашская-чувашия': 'чувашская',
    'кемеровская-кузбасс': 'кемеровская',
}
SUFFIX = ' без ао'

AO_PARENTS = {
    'Архангельская область': ['Ненецкий автономный округ'],
    'Тюменская область': ['Ханты-Мансийский Автономный округ - Югра',
                          'Ямало-Ненецкий автономный округ'],
}

def norm_region(s):
    if pd.isna(s):
        return s
    s = str(s).translate(LAT2CYR)
    s = s.lower().replace('ё', 'е').replace('\xa0', ' ')
    s = re.sub(r'[‐-―−]', '-', s)
    s = re.sub(r'\s+', ' ', s).strip()

    if 'старых границах' in s:
        return None
    if 'москва' in s:
        return 'москва'
    if 'петербург' in s:
        return 'санкт-петербург'
    if 'севастополь' in s:
        return 'севастополь'

    excl = bool(re.search(r'\b(без|кроме)\b', s))

    s = re.sub(r'\([^)]*\)?', '', s)
    s = re.sub(r',.*$', '', s)
    s = re.sub(r'\b(без|кроме)\b.*$', '', s)
    s = re.sub(r'\bавт\.', ' ', s)
    s = re.sub(r'\b(республика|автономн\w+|область|край|округа?|округов|ао)\b', '', s)
    s = re.sub(r'\s*-\s*', '-', s)
    s = re.sub(r'\s+', ' ', s).strip(' -')

    s = ALIASES.get(s, s)
    return s + SUFFIX if excl else s

# Данная функция предназначена для приведения названий регионов к единому виду
def align_names(df_target, df_main, col='region', additive=False):
    main_names = df_main[col].drop_duplicates()
    key_to_name = dict(zip(main_names.map(norm_region), main_names))

    df = df_target.copy()
    keys = df[col].map(norm_region)
    is_excl = keys.fillna('').str.endswith(SUFFIX)
    base = keys.where(~is_excl, keys.str[:-len(SUFFIX)])
    df['_target'] = base.map(key_to_name)
    df['_excl'] = is_excl
    df = df[df['_target'].notna()]

    value_cols = [c for c in df.columns if c not in (col, '_target', '_excl')]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors='coerce')


    has_excl = set(df.loc[df['_excl'], '_target'])
    is_total = ~df['_excl'] & df['_target'].isin(has_excl)
    totals = df[is_total].groupby('_target')[value_cols].first()
    df = df[~is_total]


    out = df.groupby('_target', sort=False)[value_cols].first()

    for parent, children in AO_PARENTS.items():
        if parent not in out.index:
            continue
        if parent in has_excl:
            if additive and parent in totals.index and all(c in out.index for c in children):
                calc = totals.loc[parent] - out.loc[children].sum(min_count=len(children))
                out.loc[parent] = out.loc[parent].fillna(calc)
        else:
            raise ValueError(
                f'«{parent}» без пометки «без АО». Проверьте таблицу и переименуйте строку '
                f'в «{parent} (без АО)» (или удалите/пересчитайте её), затем запустите снова.')

    missing = set(main_names) - set(out.index)
    if missing:
        print('[align_names] нет в таблице:', sorted(missing))
    return out.rename_axis(col).reset_index()




# Данная функция предназначена для заполнение пустых значений
def knn_fill(df, columns, n_neighbors=5):
    df = df.copy()
    df[columns] = df[columns].apply(pd.to_numeric, errors="coerce")
    nan_mask = df[columns].isna()

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[columns])
    scaled = KNNImputer(n_neighbors=n_neighbors, weights="distance").fit_transform(scaled)
    filled = pd.DataFrame(scaler.inverse_transform(scaled), index=df.index, columns=columns)

    df[columns] = df[columns].where(~nan_mask, filled)
    return df



# Данная функция предназначена для очистки названий регионов от лишних пробельных символов
def delete_spaces(df_list:list):
    for df in df_list:
        df['region'] = (df['region']
                        .str.replace('\xa0', ' ', regex=False)
                        .str.replace(r'\s+', ' ', regex=True)
                        .str.strip())


# Данная функция предназначена для видоизменения формата таблицы
def change_table_structure(df,  value_cols, prefix, date_col=None):
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        df['year'] = df[date_col].dt.year
        df.drop(columns=date_col, inplace=True)
    df = (
        df.groupby(['region', 'year'])[value_cols]
        .mean()
        .round(0)
        .unstack('year')
    )

    df.columns = [f'{prefix}_{col}_{year}' for col, year in df.columns]
    df = df.reset_index()
    return df



# Данная функция предназначена для таблиц, 
# имена колонок которые состоят только из годов, в них мы добавляем префикс для идентификации колонок
def name_columns(df, name=str):
    col_dict = {i:name+str(i) for i in df.columns.to_list()[1:]}
    df = df.rename(columns=col_dict)
    return df


# Данная функция предназначена для видоизменения таблиц за один год, но с разными показателями
def change_cols_dif_names(df, year, cols_to_drop=None, indexes_to_drop=None, new_column_names=None):
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)
    if indexes_to_drop:
        df.drop(indexes_to_drop, inplace=True)
    old_columns = df.columns
    if not new_column_names:
        new_columns = [str(i)+str(year) for i in list(df.columns)[1:]]
    else:
        new_columns = [i+'_'+str(year) for i in new_column_names]
    new_columns.insert(0, 'region')   
    dict_to_rename = {k:v for k, v in zip(old_columns, new_columns)}
    df = df.rename(columns=dict_to_rename)
    return df




# Данная функция предназначена для добавления в таблицу строку области без 
# автономных округов и подсчета показания на душу населения
def add_without_ao(df, total_name, new_name, pop_df, col='region'):
    total = df[df[col] == total_name]
    ao_rows = df[df[col].str.contains(f'({total_name})', regex=False)]
    if total.empty or ao_rows.empty:
        raise ValueError(f'Не найдена строка «{total_name}» или её АО')

    pop = pop_df.set_index(pop_df[col].map(norm_region))
    def pop_of(name, year):
        return pop.loc[norm_region(name), f'population_{year}']

    new_row = {col: new_name}
    for c in df.columns.drop(col):
        year = re.search(r'(\d{4})$', str(c)).group(1)
        p_ex = pop_of(total_name, year)
        p_ao = np.array([pop_of(n, year) for n in ao_rows[col]])
        r_total = pd.to_numeric(total[c], errors='coerce').iloc[0]
        r_ao = pd.to_numeric(ao_rows[c], errors='coerce').to_numpy()

        cases_total = r_total * (p_ex + p_ao.sum())
        cases_ao = np.sum(r_ao * p_ao)
        new_row[c] = round((cases_total - cases_ao) / p_ex, 1)

    return pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)






def plot_cluster_profile(grouped_data, n_clusters):
    # Нормализуем сгруппированные данные, приводя их к масштабу 0-1.
    scaler = preprocessing.MinMaxScaler()
    grouped_data = pd.DataFrame(scaler.fit_transform(grouped_data), columns=grouped_data.columns)
    # Создаем список признаков
    features = grouped_data.columns
    # Создаем пустую фигуру
    fig = go.Figure()
    # В цикле визуализируем полярную диаграмму для каждого кластера
    for i in range(n_clusters):
        # Создаем полярную диаграмму и добавляем ее на общий график
        fig.add_trace(go.Scatterpolar(
            r=grouped_data.iloc[i].values, # радиусы
            theta=features, # название засечек
            fill='toself', # заливка многоугольника цветом
            name=f'Cluster {i}', # название - номер кластера
        ))
    # Обновляем параметры фигуры
    fig.update_layout(
        showlegend=True, # отображение легенды
        autosize=False, # устаналиваем свои размеры графика
        width=800, # ширина (в пикселях)
        height=800, # высота (в пикселях)
    )
    # Отображаем фигуру
    fig.show()



# Делает медианы для рублевых признаков
def make_medians(df):
    df = df.copy()
    for c in df.columns:
        if c.startswith(('per_cap_income_', 'region_prod_')):
            df[c] = df[c] / df[c].median()
    return df

medians_tf = FunctionTransformer(make_medians)


# Делает средние за последние 3 года
def make_mean(df):
    df = df.copy()
    year_cols = [c for c in df.columns if c[-4:].isdigit()]
    prefixes = set(c[:-4] for c in year_cols)
    for p in prefixes:
        if p.startswith(('population_', 'newborns_', 'real_incomes_')):
            continue
        cols = sorted(c for c in year_cols if c[:-4] == p)
        df[p + 'last'] = df[cols[-3:]].mean(axis=1)

    real_cols = sorted(c for c in year_cols if c.startswith('real_incomes_'))
    df['real_incomes_mean'] = df[real_cols[-6:]].mean(axis=1)
    return df

mean_tf = FunctionTransformer(make_mean)



# тренд за последние 5 лет (при наличии)
def make_trends(df):
    df = df.copy()
    year_cols = [c for c in df.columns if c[-4:].isdigit()]
    prefixes = ('population_', 'birth_rate_', 'inf_mor_', 'disabled_employable_',
                'pov_percent_poverty_percent_', 'welfare_', 'region_prod_', 'alco_', 'drugs_')
    for p in prefixes:
        cols = sorted(c for c in year_cols if c[:-4] == p)[-6:]
        x = np.array([int(c[-4:]) for c in cols])
        slope = df[cols].apply(lambda r: np.polyfit(x[r.notna()], r.dropna(), 1)[0]
                               if r.notna().sum() > 1 else np.nan, axis=1)
        if p == 'population_':
            df[p + 'trend'] = slope / df[cols].mean(axis=1) * 100 
        else:
            df[p + 'trend'] = slope
    return df

trend_tf = FunctionTransformer(make_trends)

FEATURES = ['population_trend',
            'birth_rate_last', 'birth_rate_trend',
            'inf_mor_last', 'inf_mor_trend',
            'disabled_employable_last', 'disabled_employable_trend',
            'pov_percent_poverty_percent_last', 'pov_percent_poverty_percent_trend',
            'welfare_last', 'welfare_trend',
            'per_cap_income_last', 'real_incomes_mean',
            'poor_child_last',
            'small_house_last', 'live_area_by_pers_last',
            'region_prod_last', 'region_prod_trend',
            'alco_last', 'alco_trend',
            'drugs_last', 'drugs_trend']

def select_features(df):
    return df[FEATURES]


feature_pipe = Pipeline([
    ('medians', FunctionTransformer(make_medians)),
    ('mean', FunctionTransformer(make_mean)),
    ('trends', FunctionTransformer(make_trends)),
    ('select', FunctionTransformer(select_features)),
])

# признаки, у которых плохо низкое значение (у остальных плохо высокое)
LOW_IS_BAD = ['population_trend', 'birth_rate_last', 'birth_rate_trend',
              'per_cap_income_last', 'real_incomes_mean', 'live_area_by_pers_last',
              'region_prod_last', 'region_prod_trend']



# Находит выбросы по правилу 1.5 IQR только в плохую сторону
def find_outliers(df, col='region', k=1.5, low_is_bad=LOW_IS_BAD):
    res = []
    for c in df.select_dtypes('number').columns:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        if c in low_is_bad:
            mask = df[c] < q1 - k * iqr
        else:
            mask = df[c] > q3 + k * iqr
        for i in df.index[mask]:
            res.append({'feature': c, 'region': df.loc[i, col], 'value': df.loc[i, c]})
    return pd.DataFrame(res)


# Боксплоты признака по кластерам
def plot_cluster_box(df, cols, labels='labels'):
    if isinstance(cols, str):
        cols = [cols]
    for col in cols:
        fig = px.box(df.sort_values(labels), x=labels, y=col, points='all',
                     hover_data=['region', 'district'], title=col)
        fig.update_xaxes(type='category')
        fig.update_layout(width=800, height=500)
        fig.show()
