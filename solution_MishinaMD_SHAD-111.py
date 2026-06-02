"""
Алгоритм поиска аномальных респондентов в активности поисковых запросов SoS

Метод:
1. Для каждого респондента, бренда и дня недели строим историю daily_ots
2. Вычисляем модифицированный Z-score = 0.6745 * (x - median) / MAD
3. Собираем все Z-score из данных
4. Порог = медиана(Z-score) + 3 * MAD(Z-score)
5. Аномалия: Z-score > порога И count_rows >= 3

Обоснование:
- Iglewicz & Hoaglin (1993) рекомендуют порог 3.5 для модифицированного Z-score
- Но здесь порог вычисляется ИЗ данных: медиана + 3*MAD
"""

import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def load_all_parquets(folder='.'):
    files = glob.glob(os.path.join(folder, '*.parquet'))
    print(f"Найдено {len(files)} parquet файлов")

    dfs = []
    for f in files:
        print(f"  Загрузка {os.path.basename(f)}")
        df = pd.read_parquet(f)
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)
    print(f"Всего строк: {len(df_all)}")
    return df_all


def preprocess_data(df):
    print("\nПредобработка данных")

    df = df[df['BrandinDelivery'] == 1.0].copy()
    print(f"  После фильтрации BrandinDelivery=1: {len(df)} строк")

    df['Weight'] = df['Weight'].astype(float)
    df['researchdate'] = pd.to_datetime(df['researchdate'])
    df['month'] = df['researchdate'].dt.to_period('M')
    df['dayofweek'] = df['researchdate'].dt.dayofweek
    df = df[df['CategoryNameDelivery'].notna()].copy()

    print(f"  После удаления пустых категорий: {len(df)} строк")
    print(f"  Диапазон дат: {df['researchdate'].min()} - {df['researchdate'].max()}")
    print(f"  Месяцы: {sorted(df['month'].unique())}")

    return df


def calculate_daily_ots(df):
    print("\nРасчет daily_ots")

    agg_df = df.groupby(['SubjectID', 'researchdate', 'dayofweek', 'CategoryNameDelivery', 'BrandID', 'Brand'])[
        'Weight'].agg(['first', 'size']).reset_index()
    agg_df.columns = ['SubjectID', 'researchdate', 'dayofweek', 'CategoryNameDelivery', 'BrandID', 'Brand', 'Weight',
                      'count_rows']
    agg_df['daily_ots'] = agg_df['Weight'] * agg_df['count_rows']

    print(f"  Уникальных комбинаций: {len(agg_df)}")
    return agg_df


def detect_anomalies_statistical(ots_df, min_queries=3):
    """
    Статистически обоснованное обнаружение аномалий.

    Порог вычисляется из данных: медиана_всех_Zscore + 3 * MAD_всех_Zscore
    Это адаптивный порог, следующий за распределением данных.
    """
    print("\nОбнаружение аномалий (статистически обоснованный порог из данных)")

    ots_df = ots_df.sort_values('researchdate')

    grouped = ots_df.groupby(['SubjectID', 'BrandID', 'CategoryNameDelivery', 'dayofweek'])

    all_z_scores = []
    all_candidates = []

    total_groups = len(grouped)
    processed = 0

    print(f"  Шаг 1: Сбор Z-score для {total_groups} групп")

    for (subj_id, brand_id, cat_delivery, dow), group_data in grouped:
        group_data = group_data.sort_values('researchdate')

        for idx in range(1, len(group_data)):
            current = group_data.iloc[idx]
            history = group_data.iloc[:idx]

            if len(history) < 2:
                continue

            hist_values = history['daily_ots'].values
            median_hist = np.median(hist_values)
            mad_hist = np.median(np.abs(hist_values - median_hist))

            if mad_hist == 0:
                continue

            current_ots = current['daily_ots']
            modified_z = 0.6745 * (current_ots - median_hist) / mad_hist

            all_z_scores.append(modified_z)

            all_candidates.append({
                'SubjectID': subj_id,
                'researchdate': current['researchdate'],
                'BrandID': brand_id,
                'Brand': current['Brand'],
                'CategoryNameDelivery': cat_delivery,
                'daily_ots': current_ots,
                'count_rows': current['count_rows'],
                'score': modified_z,
                'median_history': median_hist,
                'mad_history': mad_hist
            })

        processed += 1
        if processed % 1000 == 0:
            print(f"    Обработано {processed} из {total_groups} групп")

    if len(all_z_scores) == 0:
        print("  Недостаточно данных для определения порога")
        return pd.DataFrame()

    # Шаг 2: Вычисляем порог из данных
    median_z = np.median(all_z_scores)
    mad_z = np.median(np.abs(all_z_scores - median_z))

    if mad_z == 0:
        auto_threshold = median_z + 3.0  # fallback, но mad_z=0 означает все z одинаковы
    else:
        auto_threshold = median_z + 3.0 * mad_z

    print(f"\n  Статистика распределения Z-score:")
    print(f"    Медиана: {median_z:.3f}")
    print(f"    MAD: {mad_z:.3f}")
    print(f"    Автоматический порог (медиана + 3*MAD): {auto_threshold:.3f}")
    print(f"    Всего Z-score: {len(all_z_scores)}")

    # Шаг 3: Отбираем аномалии
    anomalies = []
    for cand in all_candidates:
        if cand['score'] > auto_threshold and cand['count_rows'] >= min_queries:
            cand['threshold'] = auto_threshold
            cand['reason'] = (f"Респондент превысил свою историческую норму: "
                              f"daily_ots={cand['daily_ots']:.1f} (запросов={cand['count_rows']}), "
                              f"медиана_истории={cand['median_history']:.1f}, "
                              f"Z-score={cand['score']:.2f} > порога {auto_threshold:.2f} "
                              f"(медиана_всех_Z={median_z:.2f} + 3*MAD_всех_Z={mad_z:.2f})")
            anomalies.append(cand)

    anomalies_df = pd.DataFrame(anomalies) if anomalies else pd.DataFrame()
    print(f"  Найдено аномальных триггеров: {len(anomalies_df)}")

    return anomalies_df


def get_anomaly_days(anomalies_df):
    if len(anomalies_df) == 0:
        return pd.DataFrame(columns=['SubjectID', 'researchdate'])

    anomaly_days = anomalies_df[['SubjectID', 'researchdate']].drop_duplicates()
    print(f"\nУникальных пар (респондент-день) для удаления: {len(anomaly_days)}")
    return anomaly_days


def calculate_ots_after_removal(original_df, anomaly_days):
    if len(anomaly_days) == 0:
        return original_df.copy()

    merged = original_df.merge(
        anomaly_days[['SubjectID', 'researchdate']].assign(to_remove=True),
        on=['SubjectID', 'researchdate'],
        how='left'
    )
    df_clean = merged[merged['to_remove'].isna()].copy()
    df_clean = df_clean.drop(columns=['to_remove'])

    return df_clean


def plot_required_graphs(df_before, df_after, anomaly_days, output_dir):
    if len(df_before) == 0:
        print("  Нет данных для графиков")
        return

    # 1. total_ots_before_after.png
    fig, ax = plt.subplots(figsize=(14, 6))

    ots_before = df_before.groupby('researchdate')['daily_ots'].sum().reset_index()
    ots_after = df_after.groupby('researchdate')['daily_ots'].sum().reset_index()

    ax.plot(ots_before['researchdate'], ots_before['daily_ots'],
            label='До удаления', linewidth=2, color='blue')
    ax.plot(ots_after['researchdate'], ots_after['daily_ots'],
            label='После удаления', linewidth=2, color='red')

    ax.set_xlabel('Дата', fontsize=12)
    ax.set_ylabel('Суммарный OTS', fontsize=12)
    ax.set_title('Изменение общего OTS до и после удаления аномалий', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=45, ha='right', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'total_ots_before_after.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  График 1/3: total_ots_before_after.png")

    # 2. category_ots_change.png
    plt.figure(figsize=(12, 8))

    ots_before_cat = df_before.groupby('CategoryNameDelivery')['daily_ots'].sum().reset_index()
    ots_after_cat = df_after.groupby('CategoryNameDelivery')['daily_ots'].sum().reset_index()

    cat_data = ots_before_cat.merge(ots_after_cat, on='CategoryNameDelivery',
                                    suffixes=('_before', '_after'), how='outer').fillna(0)
    cat_data['change_pct'] = 0
    mask = cat_data['daily_ots_before'] > 0
    cat_data.loc[mask, 'change_pct'] = (cat_data.loc[mask, 'daily_ots_after'] - cat_data.loc[
        mask, 'daily_ots_before']) / cat_data.loc[mask, 'daily_ots_before'] * 100

    cat_data = cat_data.sort_values('change_pct')
    if len(cat_data) > 15:
        step = len(cat_data) // 15
        cat_data = cat_data.iloc[::step].head(15)

    colors = ['red' if x < 0 else 'green' for x in cat_data['change_pct']]
    plt.barh(cat_data['CategoryNameDelivery'], cat_data['change_pct'], color=colors)
    plt.xlabel('Изменение OTS (%)', fontsize=12)
    plt.ylabel('Категория', fontsize=12)
    plt.title('Изменение OTS по категориям после удаления аномалий', fontsize=14)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=1)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'category_ots_change.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  График 2/3: category_ots_change.png")

    # 3. daily_anomaly_count.png
    plt.figure(figsize=(14, 6))

    anomaly_counts = anomaly_days.groupby('researchdate').size().reset_index(name='count')
    anomaly_counts = anomaly_counts.sort_values('researchdate')

    plt.bar(anomaly_counts['researchdate'].astype(str), anomaly_counts['count'], color='coral', edgecolor='darkred',
            width=0.8)
    plt.xlabel('Дата', fontsize=12)
    plt.ylabel('Количество аномальных респондентов', fontsize=12)
    plt.title('Количество аномальных респондентов по дням', fontsize=14)

    dates = anomaly_counts['researchdate'].astype(str)
    step = max(1, len(dates) // 15)
    plt.xticks(ticks=range(0, len(dates), step), labels=dates.iloc[::step], rotation=45, ha='right', fontsize=8)

    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'daily_anomaly_count.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  График 3/3: daily_anomaly_count.png")


def plot_monthly_graphs(df_before, df_after, anomaly_days, output_dir):
    if len(df_before) == 0:
        return

    months = df_before['month'].unique()
    month_dir = os.path.join(output_dir, 'by_month')
    os.makedirs(month_dir, exist_ok=True)

    for month in months:
        month_str = str(month).replace('-', '_')

        before_month = df_before[df_before['month'] == month]
        after_month = df_after[df_after['month'] == month]
        anomalies_month = anomaly_days[anomaly_days['researchdate'].dt.to_period('M') == month]

        if len(before_month) == 0:
            continue

        fig, ax = plt.subplots(figsize=(14, 6))
        ots_before = before_month.groupby('researchdate')['daily_ots'].sum()
        ots_after = after_month.groupby('researchdate')['daily_ots'].sum()

        ax.plot(ots_before.index, ots_before.values, label='До удаления', linewidth=2, color='blue')
        ax.plot(ots_after.index, ots_after.values, label='После удаления', linewidth=2, color='red')
        ax.set_xlabel('Дата')
        ax.set_ylabel('Суммарный OTS')
        ax.set_title(f'Изменение OTS - {month}', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        plt.xticks(rotation=45, ha='right', fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(month_dir, f'ots_change_{month_str}.png'), dpi=150, bbox_inches='tight')
        plt.close()

        if len(anomalies_month) > 0:
            plt.figure(figsize=(14, 6))
            counts = anomalies_month.groupby('researchdate').size()
            plt.bar(counts.index.astype(str), counts.values, color='coral', edgecolor='darkred', width=0.8)
            plt.xlabel('Дата')
            plt.ylabel('Количество аномальных респондентов')
            plt.title(f'Аномальные респонденты по дням - {month}', fontsize=14)

            dates = counts.index.astype(str)
            step = max(1, len(dates) // 10)
            plt.xticks(ticks=range(0, len(dates), step), labels=dates[::step], rotation=45, ha='right', fontsize=8)
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig(os.path.join(month_dir, f'anomalies_by_day_{month_str}.png'), dpi=150, bbox_inches='tight')
            plt.close()

    print(f"  Месячные графики сохранены в {month_dir}")


def plot_demographic_analysis(df_before, df_after, output_dir):
    demo_dir = os.path.join(output_dir, 'demographic_analysis')
    os.makedirs(demo_dir, exist_ok=True)

    dem_cols = ['Пол', 'Возраст', 'Регион', 'Федеральный_округ', 'ResourceName', 'ResourceType', 'Platform', 'UseType']

    plots_saved = 0
    for col in dem_cols:
        if col not in df_before.columns or col not in df_after.columns:
            continue

        if df_before[col].isna().all():
            continue

        plt.figure(figsize=(12, 6))

        before_group = df_before.groupby(col)['daily_ots'].sum().reset_index()
        after_group = df_after.groupby(col)['daily_ots'].sum().reset_index()

        merged = before_group.merge(after_group, on=col, suffixes=('_before', '_after'), how='outer').fillna(0)
        merged['change_pct'] = 0
        mask = merged['daily_ots_before'] > 0
        merged.loc[mask, 'change_pct'] = (merged.loc[mask, 'daily_ots_after'] - merged.loc[mask, 'daily_ots_before']) / \
                                         merged.loc[mask, 'daily_ots_before'] * 100
        merged = merged.sort_values('change_pct')

        if len(merged) > 15:
            step = len(merged) // 15
            merged = merged.iloc[::step].head(15)

        colors = ['red' if x < 0 else 'green' for x in merged['change_pct']]
        plt.barh(merged[col].astype(str), merged['change_pct'], color=colors)
        plt.xlabel('Изменение OTS (%)', fontsize=12)
        plt.ylabel(col, fontsize=12)
        plt.title(f'Изменение OTS по характеристике "{col}"', fontsize=14)
        plt.axvline(x=0, color='black', linestyle='-', linewidth=1)

        plt.tight_layout()
        plt.savefig(os.path.join(demo_dir, f'{col}_change.png'), dpi=150, bbox_inches='tight')
        plt.close()
        plots_saved += 1

    print(f"  Аналитические графики сохранены ({plots_saved} шт.)")


def save_query_text_for_anomalies(original_df, anomaly_days, output_dir):
    if 'researchdate' in original_df.columns:
        original_df = original_df.copy()
        original_df['researchdate'] = pd.to_datetime(original_df['researchdate'])

    if len(anomaly_days) > 0:
        anomaly_days = anomaly_days.copy()
        anomaly_days['researchdate'] = pd.to_datetime(anomaly_days['researchdate'])

    anomalies_with_queries = original_df.merge(
        anomaly_days[['SubjectID', 'researchdate']],
        on=['SubjectID', 'researchdate'],
        how='inner'
    )

    if len(anomalies_with_queries) > 0:
        queries_dir = os.path.join(output_dir, 'anomaly_queries')
        os.makedirs(queries_dir, exist_ok=True)

        saved = 0
        for (subj, date), group in anomalies_with_queries.groupby(['SubjectID', 'researchdate']):
            queries = group['QueryText'].dropna().unique()[:20]
            date_str = pd.to_datetime(date).strftime('%Y-%m-%d')

            with open(os.path.join(queries_dir, f'anomaly_queries_{subj}_{date_str}.txt'), 'w', encoding='utf-8') as f:
                f.write(f"Респондент: {subj}\n")
                f.write(f"Дата: {date_str}\n")
                f.write(f"Всего запросов за день: {len(group)}\n")
                f.write(f"Уникальных поисковых запросов (первые 20):\n")
                for q in queries:
                    f.write(f"  - {q}\n")
            saved += 1

        print(f"  Файлы с запросами сохранены ({saved} шт.)")
    else:
        print("  Нет запросов для сохранения")


def main():
    print("Поиск аномальных респондентов в активности поисковых запросов SoS")
    print("\n Метод:")
    print("  - Порог вычисляется из данных: медиана_всех_Z + 3*MAD_всех_Z")
    print("  - Аномалия = Z-score > порога И запросов >= 3")

    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)

    df_raw = load_all_parquets('.')
    df_processed = preprocess_data(df_raw)
    ots_data = calculate_daily_ots(df_processed)

    # Статистически обоснованный метод
    all_anomalies = detect_anomalies_statistical(ots_data, min_queries=3)

    anomaly_days = get_anomaly_days(all_anomalies)

    print("\nСохранение результатов...")

    if len(anomaly_days) > 0:
        anomaly_days[['SubjectID', 'researchdate']].to_csv(
            os.path.join(output_dir, 'anomalies.csv'), index=False
        )
        print(f"  anomalies.csv ({len(anomaly_days)} записей)")
    else:
        pd.DataFrame(columns=['SubjectID', 'researchdate']).to_csv(
            os.path.join(output_dir, 'anomalies.csv'), index=False
        )
        print("  anomalies.csv (пустой)")

    if len(all_anomalies) > 0:
        if 'Brand' not in all_anomalies.columns:
            all_anomalies['Brand'] = ''

        reasons_cols = ['SubjectID', 'researchdate', 'BrandID', 'Brand', 'CategoryNameDelivery',
                        'daily_ots', 'score', 'threshold', 'reason']
        for col in reasons_cols:
            if col not in all_anomalies.columns:
                all_anomalies[col] = ''

        all_anomalies[reasons_cols].to_csv(
            os.path.join(output_dir, 'anomaly_reasons.csv'), index=False
        )
        print(f"  anomaly_reasons.csv ({len(all_anomalies)} записей)")
    else:
        empty_reasons = pd.DataFrame(columns=['SubjectID', 'researchdate', 'BrandID', 'Brand',
                                              'CategoryNameDelivery', 'daily_ots', 'score', 'threshold', 'reason'])
        empty_reasons.to_csv(os.path.join(output_dir, 'anomaly_reasons.csv'), index=False)
        print("  anomaly_reasons.csv (пустой)")

    # Подготовка для графиков
    df_before_graph = ots_data.copy()

    demo_cols = ['Пол', 'Возраст', 'Регион', 'Федеральный_округ', 'ResourceName', 'ResourceType', 'Platform', 'UseType']
    demo_data = df_processed[
        ['SubjectID', 'researchdate', 'CategoryNameDelivery', 'BrandID', 'Brand'] + demo_cols].drop_duplicates()
    df_before_graph = df_before_graph.merge(demo_data,
                                            on=['SubjectID', 'researchdate', 'CategoryNameDelivery', 'BrandID',
                                                'Brand'], how='left')

    if len(anomaly_days) > 0:
        df_after_graph = calculate_ots_after_removal(df_before_graph, anomaly_days)
    else:
        df_after_graph = df_before_graph.copy()

    df_before_graph['month'] = df_before_graph['researchdate'].dt.to_period('M')
    df_after_graph['month'] = df_after_graph['researchdate'].dt.to_period('M')

    print("\nПостроение графиков...")
    plot_required_graphs(df_before_graph, df_after_graph, anomaly_days, output_dir)
    plot_monthly_graphs(df_before_graph, df_after_graph, anomaly_days, output_dir)
    plot_demographic_analysis(df_before_graph, df_after_graph, output_dir)

    save_query_text_for_anomalies(df_raw, anomaly_days, output_dir)

    # Итоговая статистика
    print("ИТОГОВАЯ СТАТИСТИКА")

    total_respondents = df_before_graph['SubjectID'].nunique()
    total_anomaly_respondents = anomaly_days['SubjectID'].nunique() if len(anomaly_days) > 0 else 0
    total_ots_before = df_before_graph['daily_ots'].sum()
    total_ots_after = df_after_graph['daily_ots'].sum()

    print(f"Всего уникальных респондентов: {total_respondents}")
    print(f"Уникальных респондентов с аномалиями: {total_anomaly_respondents}")
    if total_respondents > 0:
        print(f"Доля аномальных респондентов: {total_anomaly_respondents / total_respondents * 100:.2f}%")
    print(f"Суммарный OTS до удаления: {total_ots_before:,.2f}")
    print(f"Суммарный OTS после удаления: {total_ots_after:,.2f}")
    if total_ots_before > 0:
        print(f"Сохранено OTS: {total_ots_after / total_ots_before * 100:.2f}%")
    print(f"Всего аномальных дней: {len(anomaly_days)}")
    print(f"Всего триггеров аномалий: {len(all_anomalies)}")

    print()
    print("Результаты в папке 'output/'")



if __name__ == "__main__":
    main()