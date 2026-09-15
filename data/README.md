# Data

| | |
|---|---|
| File | `Tetuan City power consumption.csv` (4.2 MB, 52,416 rows + header) |
| Source | UCI Machine Learning Repository #849, *Power Consumption of Tetouan City*: https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city |
| Direct download (zip) | https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0): redistribution allowed with attribution |
| Citation | A. Salam and A. El Hibaoui, *Power Consumption of Tetouan City* [Dataset], UCI ML Repository, 2018. https://doi.org/10.24432/C5B034 |
| MD5 of the file used | `03d1833b9c7b4fb5f218a67bcb5ed299` |

**Placement.** Keep the CSV exactly at `data/Tetuan City power consumption.csv`. If it is missing, the notebook (§0.2) downloads the zip above and extracts it here automatically. If the download fails (no internet), download the zip manually, unzip it and put the CSV in this folder.

**Columns.** `DateTime` (10-min steps, 1 Jan 2017 00:00 to 30 Dec 2017 23:50), `Temperature`, `Humidity`, `Wind Speed`, `general diffuse flows`, `diffuse flows`, `Zone 1 Power Consumption`, `Zone 2  Power Consumption`, `Zone 3  Power Consumption`. The source file has double spaces in the Zone 2 and Zone 3 names; the notebook normalises them.
