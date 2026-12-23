# How others forecast water supply from snow, and what this project took from it

Read in December 2026. "Read" means the text itself was opened; items known only from a search summary are marked.

## What operational forecasters do

- **California, Bulletin 120.** Snow water at each station is taken as a share of its 1 April average, and the forecast is April–July natural runoff. Future weather is filled in with climatology; since 2023 a 6-day rain forecast is added. The state's own review of 2023 blames forecast errors mainly on spring weather that differed from climatology and on unusual temperatures ([DWR, read](https://snow.water.ca.gov/challenges)). The equations are regressions on snow so far, precipitation so far and runoff so far ([DWR exhibit, search summary](https://www.waterboards.ca.gov/waterrights/water_issues/programs/hearings/byron_bethany/docs/exhibits/pt/wr17.pdf)).
- **US west, NRCS.** Principal-component regression on snow, accumulated precipitation and earlier streamflow (described in Modi et al., below). Its successor blends several statistical and machine-learning models ([Fleming and Goodbody 2019, abstract read](https://nrcs-prod.azureedge.us/sites/default/files/2022-11/A%20Machine%20Learning%20Metasystem%20for%20Robust.pdf)).

## What research says

- **Snow does not automatically help.** Modi et al. trained an LSTM on 664 basins and compared it with NRCS forecasts in 76 basins, 2011–2020. Versions with a simplified treatment of snowmelt did *worse* than versions with no snow in high-snow regions; the version using past years' real snow build-up and melt matched NRCS ([read](https://par.nsf.gov/servlets/purl/10607922)).
- **Simple methods hold up.** A comparison in five Pacific Northwest basins found lower-complexity techniques competitive with complex ones, and warned that small samples must be handled rigorously ([Mendoza et al. 2017, read](https://hess.copernicus.org/articles/21/3915/2017/hess-21-3915-2017.pdf)).
- **Dropping past years costs skill.** Beckers et al. pick past years that resemble the present, then have to generate extra ones to make up for the smaller ensemble ([2016, read](https://hess.copernicus.org/articles/20/3277/2016/hess-20-3277-2016.pdf)).
- **Dry soils caused the 2021 miss.** After a drought, soil and rock soak up snowmelt before it reaches rivers. Including that cut the median 2021 error from 18% to 2% at 6 Sierra Nevada water-supply basins ([Lapides et al. 2022, read](https://par.nsf.gov/servlets/purl/10403375)).
- **In Reclamation's forecasting contest** (26 sites), most winners used boosted trees with snow and earlier streamflow, pooled across sites ([DrivenData, read](https://blog.drivendata.org/blog/water-supply-forecast-and-final-winners)).

## What that means here

| finding | in this project |
|---|---|
| Snow as a share of each station's normal | same, but "normal" uses earlier years only |
| Keep every past year | paths are shifted to this year's snow, not selected or weighted |
| Boosted trees are the strong rival | included as a baseline, with the same snow data |
| Small samples need care | 20 settings, chosen on 1996–2009; intervals resample whole years |
| Officials also use runoff and precipitation | tested below |
| Dry soils after a dry year | tested below, using last year's precipitation |

These sources forecast **river runoff**. This project forecasts **reservoir storage crossing a line**, which also depends on how dams are run, so the scores are not comparable with theirs. It has not been compared with Bulletin 120.

## Do the other inputs help? No.

`python bench_inputs.py`, design years 1996–2009, mean Brier skill over 30, 60, 90 and 180 days, best of 9 settings for each set (`docs/results_inputs.json`):

| inputs | skill |
|---|---|
| **snow (used)** | **0.527** |
| snow + rain since October | 0.526 |
| rain since October | 0.523 |
| snow + rain + last year's precipitation | 0.518 |
| snow + last year's precipitation | 0.516 |
| snow + runoff + rain | 0.495 |
| none | 0.494 |
| snow + runoff | 0.492 |
| last year's precipitation | 0.484 |
| runoff since October | 0.472 |

Nothing beat snow alone, so the forecast was left as it was, and none of the alternatives was run on the 2010–2026 test years. The top three are too close to separate: rain and snow carry much the same information. Runoff made things worse, plausibly because the storage level already contains it. Last year's precipitation is a crude stand-in for soil dryness, and these design years hold few deep droughts, so this does not contradict Lapides et al.

## What would be worth trying next

A real soil-moisture or evapotranspiration record, daily snow sensors to follow the melt between surveys, and a 6-day weather forecast archive.
