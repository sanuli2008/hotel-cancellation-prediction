# Data

The raw data is not stored in this repo. Download it before running anything.

**Dataset:** Hotel Booking Demand: 119,390 bookings from a city hotel and a resort hotel in Portugal (July 2015 – August 2017).

**Source:** Antonio, N., Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49. Also available on Kaggle ("Hotel booking demand") and in the TidyTuesday project.

## Download

Save the file as `data/raw/hotel_bookings.csv`:

```bash
curl -L -o data/raw/hotel_bookings.csv https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv
```

On Windows PowerShell:

```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv" -OutFile "data/raw/hotel_bookings.csv"
```

## Generated files

`python -m src.export_powerbi` creates `data/processed/hotel_bookings_dashboard.csv`, a cleaned file with revenue columns for the Power BI dashboard.
