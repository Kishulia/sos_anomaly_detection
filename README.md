# Поиск аномальных респондентов SoS

## Запуск
python solution_MishinaMD_SHAD-111.py

## Требования
pip install -r requirements.txt

## Входные данные
Все parquet файлы должны лежать в той же папке, что и скрипт.

## Выходные данные
Папка output/ с файлами:
- anomalies.csv - список пар SubjectID, researchdate для удаления
- anomaly_reasons.csv - диагностика с причинами каждой аномалии
- total_ots_before_after.png - график изменения OTS
- category_ots_change.png - изменение OTS по категориям
- daily_anomaly_count.png - количество аномалий по дням
- by_month/ - графики по месяцам
- demographic_analysis/ - графики по демографии
- anomaly_queries/ - тексты запросов аномальных респондентов
