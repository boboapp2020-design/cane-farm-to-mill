# Digital Agriculture Technologies in Sugarcane and the Global Production Landscape / Outlook

Research date: 14 Dec 2026. Scope: global, emphasis 2018-2026, Thailand-specific where available. About 18 search/fetch calls were made, so some sub-topics are thin; these are marked under Gaps.

---

## A1. Remote sensing (Sentinel-2, Landsat, UAV) for cane yield, sugar content (CCS/TRS), crop mapping and burnt-area detection, with ML accuracy

### Takeaway
Satellite + machine-learning yield models for sugarcane usually reach R² 0.70-0.87, with RMSE of about 4-20 t/ha depending on scale and region. Random Forest is the most common best performer. The best Thai field-level result is Kalasin 2022 (RFR, R² 0.79, RMSE 3.93 t/ha). Remote prediction of sugar *quality* (CCS/Brix/Pol) is much less mature: the best UAV result found is R² about 0.68 for CCS, from a small sample.

### Cited Findings
**Yield: Thailand**
- Som-ard et al. (2024), *Land* 13(9):1481. Tha Khan Tho District, Kalasin (about 39,360 ha, smallholder plots often <1 ha). Data: 75 field plots (60 train / 15 validation; observed yield 43.75-112.50 t/ha, mean 96 t/ha), 49 Sentinel-2 L2A scenes and 7 Landsat 8/9 scenes (Oct-Dec 2022), 234 features (bands + NDVI, NDWI, EVI, NDII, GNDVI, SAVI, RVI, MSI). Models compared: MLR, stepwise MLR, PLS, RFR, SVR. Best was **RFR: R² = 0.79, MSE = 15.42, RMSE = 3.93 t/ha**. MLR was weakest (R² about 0.40, MSE 173). — [MDPI Land, DOI 10.3390/land13091481](https://doi.org/10.3390/land13091481)
- In the same study, the most important features came from **November imagery (peak canopy greenness)**, with NDWI and NDVI among the top variables. The RFR map covered 2,364 fields: mapped yield 59.5-108.7 t/ha (mean 93.06 t/ha), estimated production 236,606 t against 210,327 t in OCSB statistics. That is an average overestimate of 3.79 t/ha (6.67%). — [Land 13(9):1481](https://www.mdpi.com/2073-445X/13/9/1481)
- Som-ard et al. (2024), *Precision Agriculture*. Udon Thani, integrating UAV RGB with Sentinel-2 and Random Forest across multiple scales. Cited in the Land paper as **R² 0.84, RMSE 6.88 t/ha**. — [Precision Agriculture, DOI 10.1007/s11119-024-10124-1](https://link.springer.com/article/10.1007/s11119-024-10124-1) (metrics as cited in [Land 13:1481](https://doi.org/10.3390/land13091481); full text was paywalled and not verified directly)
- Suwanlee et al. (2024), Udon Thani, Sentinel-1 + Sentinel-2. R² 0.86, RMSE 9.61 for **biomass** (not cane yield). — cited in [Land 13:1481](https://doi.org/10.3390/land13091481)
- An earlier review (Som-ard et al., 2021) reported RFR R² >0.65 for small fields in cloudy regions. — cited in [Land 13:1481](https://doi.org/10.3390/land13091481)

**Yield: other countries (as tabulated in Som-ard et al. 2024)** — [Land 13:1481](https://doi.org/10.3390/land13091481)
| Study | Location | Data | R² | RMSE (t/ha) |
|---|---|---|---|---|
| Rahman & Robson 2020 | Bundaberg, Australia | Landsat-8 + Sentinel-2 | 0.87 | 11.33 |
| Canata et al. 2021 | Botucatu, Brazil | Sentinel-2 | 0.70 | 4.63 |
| Shendryk et al. 2021 | NE Queensland, Australia | Sentinel-1 + Sentinel-2 | up to 0.80 | 16 |
| Abebe et al. 2022 | Wonji-Shoa, Ethiopia | Landsat-8 + Sentinel-2 | 0.85 | 12.95 |
| Dimov et al. 2022 | Metahara, Ethiopia | Sentinel-2 | 0.84 | 20.40 |
- County-scale China: XGBoost combining 10-m Sentinel-1 VOD and Sentinel-2 GRVI was reported as "high-precision" sugarcane yield prediction (metrics not retrieved). — [European Journal of Agronomy, ScienceDirect S1161030123001570](https://www.sciencedirect.com/science/article/abs/pii/S1161030123001570)
- A 2026 systematic review of Sentinel-2 for crop yield estimation (arXiv 2603.23779) includes sugarcane studies and lists Som-ard 2024 at R² 0.79. — [arXiv 2603.23779](https://arxiv.org/pdf/2603.23779)

**Sugar content (CCS / Brix / Pol / fibre)**
- Chea et al. (2020), *Sugar Tech*. MicaSense RedEdge on a six-rotor UAS, modelling Brix, Pol, fibre and CCS from vegetation indices. The best CCS model used a red-edge index (**R² = 0.68**) and was variety-independent. Brix models were variety-dependent. Sampling was small: 4 stalks per variety, 3 varieties. — [Sugar Tech, DOI 10.1007/s12355-020-00802-5](https://link.springer.com/article/10.1007/s12355-020-00802-5)
- Satellite/AI prediction of sugarcane quality attributes is an emerging topic, e.g. "AI-Driven Prediction of Sugarcane Quality Attributes Using Satellite Imagery" (2024). — [ResearchGate 379319646](https://www.researchgate.net/publication/379319646_AI-Driven_Prediction_of_Sugarcane_Quality_Attributes_Using_Satellite_Imagery) (metrics not retrieved)
- Maturity classification from UAV multispectral data with a CNN (Sri Lanka): up to 93% accuracy on NIR images. This is classification, not CCS regression. — [Ceylon Journal of Science 55(2)](https://reference-global.com/article/10.4038/cjs.v55i2.8865)
- An earlier Mitr Phol / NSTDA / IBM pilot (around 2019-2020) built a dashboard/app forecasting crop health, soil moisture, pest risk, expected yield **and a commercial cane sugar (CCS) index**. — [The Spoon](https://thespoon.tech/ibm-to-use-iot-watson-and-data-to-boost-sugar-cane-production-in-thailand/); [Nation Thailand](https://www.nationthailand.com/Startup_and_IT/30365479)

**Burnt-area detection**
- Thailand smallholders, 2019-20 season: Harmonized Landsat Sentinel-2 (HLS) with SVM and ANN. The **ANN estimated 51.1% burnt area against 48.7% reported by OCSB**; the SVM estimated 62.9%. The ANN was more accurate at both pixel and regional scale. The authors note that existing burned-area products underperform on smallholder crop-residue burns. — [Smart Agricultural Technology 6 (2023) 100347](https://www.sciencedirect.com/science/article/am/pii/S2772375523001764); [UMD LCLUC PDF](https://www.lcluc.umd.edu/sites/default/files/lcluc_documents/1-s2.0-S2772375523001764-main.pdf); [USDA ARS record](https://www.ars.usda.gov/research/publications/publication/?seqNo115=400396)

**Crop mapping / area**
- A global 10-m sugarcane map was produced from Sentinel data (ESSD 2024). — [ESSD 16:4931, 2024](https://essd.copernicus.org/articles/16/4931/2024/essd-16-4931-2024.pdf)
- In-season sugarcane planting mapping from Sentinel-2 (Florida), using burnt fields as training labels. — [UAEU research portal](https://research.uaeu.ac.ae/en/publications/in-season-mapping-of-sugarcane-planting-based-on-sentinel-2-image/)
- Mitr Phol used UAV + digital camera imagery to classify cane area and crop condition (about 1 km² site, Chaiyaphum). — [ISSCT Proceedings via SASRI DocHub](https://dochub.sasri.org.za/server/api/core/bitstreams/74e5b407-f900-4549-8451-74482c3421f7/content)

### Inferences
- For a Thai mill's cane-supply forecasting, Sentinel-2 November composites with RFR are a proven baseline: about ±4-7 t/ha at field level, roughly ±5-7% bias against OCSB totals. Adding UAV data helps at intra-field scale.
- Remote CCS prediction is still research-grade (R² about 0.68, tiny samples). Mill-side CCS forecasting likely still needs ground sampling (pre-harvest Brix/CCS) fused with imagery and weather.
- Burnt-cane mapping with HLS + ANN can reproduce OCSB burn statistics to within about 2-3 percentage points. That makes it usable for auditing burnt-cane deliveries.

### Gaps
- Crop-age / ratoon-age mapping accuracy studies were not retrieved.
- No peer-reviewed TRS (Brazil) remote prediction metrics were found.
- Full metrics for Som-ard 2024 *Precision Agriculture* were paywalled and are cited second-hand.
- Deep-learning (LSTM/CNN) sugarcane yield accuracy figures were not retrieved.

---

## A2. IoT, precision agriculture, VRA, GPS auto-steer, spraying drones, and digital cane supply / harvest-scheduling platforms

### Takeaway
Large integrated players (Mitr Phol in Thailand, Solinftec-served mills in Brazil) have operational GPS guidance, cane MIS, digital contracting and AI-based harvest/logistics orchestration. Peer-reviewed quantitative evidence on IoT/VRA/drone-spraying benefits for sugarcane was **not** found in this pass.

### Cited Findings
- **Mitr Phol (Thailand)** reports:
  - a Cane Management Information System integrating geographic, contractual and financial data to make cane transactions with farmers more efficient and transparent
  - digital cane contracting
  - GPS guidance for large-scale planting and harvesting
  - AI/ML for land management, crop-health monitoring, yield forecasting and harvest monitoring under its "Farm Focus Project"
  - [Mitr Phol Sustainability, Farm Management](https://sustainability.mitrphol.com/en/environmental/farm-management/)
- **Farmdar** (Singapore-based AI/satellite platform) works with Mitr Phol, TRR Group and Cristalla on cane visibility and harvest planning in Thailand (article from about mid-2026). — [Nation Thailand](https://www.nationthailand.com/business/corporate/40067198)
- The IBM / Mitr Phol / NSTDA pilot used IoT sensors + Watson for soil moisture, pest risk, yield and CCS index forecasting. — [The Spoon](https://thespoon.tech/ibm-to-use-iot-watson-and-data-to-boost-sugar-cane-production-in-thailand/)
- The Thailand BOI review covers smart-farming adoption, including sugar. — [BOI Thailand Investment Review Vol.30](https://www.boi.go.th/upload/content/TIR7_Aw_Smart%20farming_5e5dc88fa8284.pdf)
- **Solinftec (Brazil)**: its AI engine "ALICE" coordinates harvesters, transport trucks and mill processing schedules in real time (as cited in a US DOL report). — [US DOL ILAB Brazil Sugarcane Report](https://www.dol.gov/sites/dolgov/files/ILAB/Brazil%20Sugarcane%20Report_508.pdf)
- Solinftec's own 2023 sustainability report claims its solutions are applied on more than 12 million ha. — [Solinftec Sustainability Report 2023](https://www.solinftec.com/wp-content/uploads/2024/07/Relatorio-Sustentabilidade-Solinftec-2023-EN.pdf)
- Older 2019 media figures differ: 2.4 Mha managed per [AgriNovus Indiana](https://agrinovusindiana.com/2019/05/31/this-firm-harnesses-ai-big-data-to-make-farms-more-efficient/), and a claim of about 65% of Brazil's sugarcane per [AgFunderNews](https://agfundernews.com/the-road-to-automated-agriculture-begins-in-brazil). All of these are vendor-reported and unverified.
- Solinftec's Solix field robots are reported at about 100 units covering 18,000 ha. — [Futurofood](https://futurofood.com/futurofood-article-solinftec-ai-autonomous-robots-sugarcane-fields)
- UAV multispectral data has been used to predict sugarcane nitrogen concentration and irrigation level, as a basis for VRA. — [PMC9003411](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9003411/)
- Brazil cane harvest logistics context: about 8.7 Mha harvested in 2024/25 at about 77 t/ha (CONAB, cited by DOL), with cane hauled by truck. — [US DOL ILAB report](https://www.dol.gov/sites/dolgov/files/ILAB/Brazil%20Sugarcane%20Report_508.pdf)

### Inferences
- Thai mill digital platforms appear to combine three elements: (1) a cane MIS/contract registry, (2) satellite analytics, possibly via third parties like Farmdar, and (3) GPS-guided mechanised green-cane harvest. These line up with the 97% green-cane share (see B1).

### Gaps
- No peer-reviewed accuracy or ROI figures were found for IoT soil-moisture networks, VRA fertiliser, auto-steer (e.g. row-damage or compaction reductions) or drone spraying in sugarcane.
- KTIS, Thai Roong Ruang and other Thai mill apps were not documented.
- Solinftec's current share of Brazilian cane was not verified.

---

## B1. Global production landscape and outlook 2020-2027 (USDA FAS, FAOSTAT, OECD-FAO, Thailand specifics)

### Takeaway
World centrifugal sugar output peaked at **187.1 Mt raw value in 2025/26**. USDA (Nov 2026) forecasts **178.1 Mt in 2026/27 (-5%)** because of El Niño drought in India/Thailand and excess rain in Brazil. Global ending stocks are forecast at 39.8 Mt, the lowest since 2011/12. Brazil (about 40-45 Mt) and India (about 28-34 Mt) dominate. Thailand is the #2-3 exporter (6-7 Mt). Thailand's 2025/26 crop of 103 Mt cane had a record 97% green-cane share and an OCSB extraction of about 110 kg sugar per tonne of cane.

### Cited Findings
**USDA FAS Sugar: World Markets and Trade, November 2026** (1,000 t raw value; MY 22/23 | 23/24 | 24/25 | 25/26 | 26/27 May fcst | 26/27 Nov fcst) — [USDA FAS PSD circular, Nov 2026](https://apps.fas.usda.gov/psdonline/circulars/sugar.pdf) (archived at [apps.fas.usda.gov/psdonline/circulars/2026/11/sugar.pdf](https://apps.fas.usda.gov/psdonline/circulars/2026/11/sugar.pdf))
| Country | 22/23 | 23/24 | 24/25 | 25/26 | 26/27 (May) | 26/27 (Nov) |
|---|---|---|---|---|---|---|
| Brazil | 38,050 | 45,544 | 43,700 | 43,295 | 42,500 | 40,500 |
| India | 37,000 | 29,500 | 28,000 | 30,000 | 33,600 | 29,500 |
| EU-27 (beet) | 13,811 | 15,699 | 16,697 | 16,258 | 14,353 | 13,154 |
| China | 8,960 | 9,960 | 11,160 | 12,950 | 12,700 | 13,370 |
| Thailand | 11,059 | 8,808 | 10,240 | 11,528 | 9,500 | 9,500 |
| United States | 8,392 | 8,448 | 8,525 | 8,457 | 7,993 | 7,729 |
| Pakistan | 6,860 | 6,560 | 5,860 | 7,060 | 6,910 | 6,910 |
| Mexico | 5,537 | 4,986 | 5,057 | 5,645 | 5,451 | 5,610 |
| Australia | 4,300 | 4,035 | 3,810 | 3,830 | 4,180 | 4,000 |
| **World** | 178,757 | 179,599 | 181,183 | 187,118 | 184,854 | 178,083 |
(Note: the table was reconstructed from pdftotext raw output. Values match the narrative text, e.g. Brazil 40.5, India 29.5, Thailand 9.5, China 13.4, World 178.1 Mt.)
- 2026/27 world consumption is 176.4 Mt (flat). Exports fall 5% to 61.5 Mt, imports 55.2 Mt. **Ending stocks fall 12% to 39.8 Mt, lowest since 2011/12.** — [USDA FAS Nov 2026](https://apps.fas.usda.gov/psdonline/circulars/sugar.pdf)
- Country drivers for 2026/27 — [USDA FAS Nov 2026](https://apps.fas.usda.gov/psdonline/circulars/sugar.pdf):
  - **Brazil** -6% to 40.5 Mt: heavy Centre-South rains lowered TRS and cane quality, with more cane diverted to ethanol. Exports 31.7 Mt.
  - **India** 29.5 Mt: weak monsoon cut cane and sugar recovery. Ending stocks 4.3 Mt, a 20-year low. Exports 3.1 Mt, a decade low.
  - **Thailand** 9.5 Mt (-18%): El Niño and competition from cassava. Exports rebound to 7.0 Mt.
  - **China** 13.4 Mt: cane-led growth, production up >20% since 2020/21. Imports 3.6 Mt.
  - **Mexico** 5.6 Mt: input costs and pests.
- 2025/26 major exporters: Brazil 34.05 Mt, Thailand 6.2 Mt, India 3.55 Mt. — [USDA FAS Nov 2026](https://apps.fas.usda.gov/psdonline/circulars/sugar.pdf)
- World sugar prices (ICE No.11) rose more than 20% year on year by late 2026 on El Niño supply shocks, from multi-year lows about six months earlier. — [USDA FAS Nov 2026](https://apps.fas.usda.gov/psdonline/circulars/sugar.pdf)
- The December 2025 FAS edition had forecast 2025/26 world production at 189.3 Mt (+8.3 Mt year on year), later revised to 187.1 Mt. — [USDA FAS Dec 2025](https://www.fas.usda.gov/sites/default/files/2025-12/sugar.pdf)
- FAO Food Outlook (Nov 2025): 2025/26 world sugar trade forecast at 65.2 Mt (+3.0%). — [FAO Food Outlook Nov 2025](https://openknowledge.fao.org/server/api/core/bitstreams/c6c5ab30-5487-4734-adad-04394f439a82/content)

**Cane area and yield (FAOSTAT 2023, via secondary aggregators; verify in FAOSTAT)**
- World sugarcane production is about 2.0 billion t on about 26 Mha. Brazil holds about 39% of global cane output. — [FAOSTAT Analytical Brief 96](https://openknowledge.fao.org/server/api/core/bitstreams/df90e6cf-4178-4361-97d4-5154a9213877/content); [CommodityOrigins](https://commodityorigins.com/commodities/sugar/)
- Brazil about 782.6 Mt / 10.07 Mha / **77.7 t/ha**. India about 490.5 Mt / 5.89 Mha / **83.3 t/ha**. Thailand about 94.0 Mt / 1.64 Mha / **57.4 t/ha** (2023). — [AtlasBig (FAO data)](https://ie.atlasbig.com/agriculture/countries-by-sugarcane-production); [AtlasBig sugar](https://www.atlasbig.com/countries-by-sugar-production)
- Brazil 2024/25 (CONAB): about 8.7 Mha harvested, about 77 t/ha. — [US DOL ILAB](https://www.dol.gov/sites/dolgov/files/ILAB/Brazil%20Sugarcane%20Report_508.pdf)

**Thailand (USDA GAIN Thailand Sugar Annual TH2026-0011, 20 Apr 2026)** — [FAS GAIN Thailand Sugar Annual](https://fas.usda.gov/data/thailand-sugar-annual-9); [PDF mirror (APEDA)](https://agriexchange.apeda.gov.in/MarketReport/1039705032026421145036177.pdf)
- Sugarcane, MY 2024/25 | 2025/26 | 2026/27 forecast:
  - area harvested 1,565 | 1,579 | 1,556 thousand ha
  - cane production 95.9 | 103.0 | 95.0 Mt (computed yield about 61.3 | 65.2 | 61.1 t/ha)
  - cane to ethanol about 2.8 Mt per year
- Sugar production (Post): 10.24 | 11.26 | 9.50 Mt.
- **Green (unburnt) cane share: 97% in MY 2025/26 (record), against 85% in 2024/25 and a 10-year average of 63%.** OCSB has paid a green-cane premium since June 2021, and Post treats fire-free harvest as structural.
- **OCSB extraction: about 110 kg sugar per t cane** at 97% green cane. The report's Table 3 lists sugar yield per t cane of 100.51 / 103.84 / 103.00 kg and molasses 39.92 / 35.66 / 35.00 kg. Column years were inferred as 2024/25-2026/27 from the matching farm-price row: 1,126 / 890 / 940 baht/t.
- The initial cane price for MY 2025/26 is 890 baht/t (about $29/t), 23% below the 1,160 baht/t of 2024/25 and the lowest since 2020/21. This is driving a shift to cassava, with planted area forecast down 1.5% in 2026/27.
- There are two juice-based ethanol plants (total capacity 2.8 Mt cane equivalent). One serves fuel ethanol (about 1.0 Mt cane); the other serves industrial uses including **bioplastics**.

**OECD-FAO Agricultural Outlook 2025-2034**
- Global sugar production is projected to grow about 15% over the outlook period. **About 24% of global sugar crops are projected to go to ethanol by 2034.** Sugar/ethanol allocation in Brazil remains driven by relative prices. Real sugar prices are expected to ease slightly. — [OECD-FAO Outlook 2025-2034, Sugar chapter](https://www.oecd.org/en/publications/2025/07/oecd-fao-agricultural-outlook-2025-2034_3eb15914/full-report/sugar_a824c3c3.html); [FAO PDF](https://openknowledge.fao.org/server/api/core/bitstreams/b9c3e378-457e-4ee0-8b8c-ebc6fcb6f1e7/content) (chapter page returned 403; figures are from search snippets)
- India's share of sugar diverted to ethanol is reported to rise from about 9% to **22% by 2034** (press summary of OECD-FAO). — [ChiniMandi](https://www.chinimandi.com/indias-ethanol-drive-expected-to-use-22-of-sugar-output-by-2034-oecd-fao-report/)
- [OECD-FAO Biofuels chapter](https://www.oecd.org/en/publications/oecd-fao-agricultural-outlook-2025-2034_601276cd-en/full-report/biofuels_6d29857a.html): first-generation (maize/sugar) ethanol continues to dominate.

### Inferences
- Thailand's cane yield (about 57-65 t/ha) is roughly 15-25% below Brazil (about 77 t/ha) and India (about 83 t/ha). The gap is mostly due to rain-fed production. Its recovery gains since 2021 come mainly from green-cane policy rather than field yield.
- 2026/27 is a deficit year (production 178.1 Mt vs consumption 176.4 Mt, but stocks falling). Price support may partially offset Thailand's low farm-gate cane price.

### Gaps
- FAOSTAT 2023/2024 values were not pulled directly from FAOSTAT, so verify them.
- Pakistan, China, Mexico and Australia cane area/yield (t/ha) and ISO balance-sheet figures were not retrieved.
- Australia CCS and Brazil ATR/TRS (kg/t) benchmarks were not retrieved; the Nov 2026 FAS report only says Brazil TRS was lowered.
- The OECD-FAO baseline-year ethanol share was not confirmed.

---

## B2. Research directions: diversification (ethanol, bioelectricity, SAF, bioplastics), Bonsucro certification, carbon footprint, and bibliometric trends

### Takeaway
Sugarcane science is dominated by bagasse/bioenergy topics, with Brazil, the USA and India leading output. Ethanol diversion is structurally rising (24% of global sugar crops by 2034). Bonsucro certifies about 7.8% of world sugar. Cradle-to-gate cane sugar footprints are about 0.23-0.55 kg CO2e/kg, and residue burning is a major hotspot.

### Cited Findings
**Bibliometrics**
- Scopus 1858-2019 VOSviewer mapping: the dominant research clusters are **bagasse and bioenergy**, with agronomy/crop yield second. The most prolific and most-cited countries are **Brazil, USA and India**. — [Plants/PMC6765814 "What Has Been the Focus of Sugarcane Research?"](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6765814/)
- Bagasse as a renewable energy resource (WoS 2005-2024): 26,663 records screened down to 657. Themes: conversion routes, economics, environmental impact. — [ACS Sustainable Resource Management, DOI 10.1021/acssusresmgt.5c00253](https://pubs.acs.org/doi/10.1021/acssusresmgt.5c00253)
- Sugarcane and biodiversity (WoS 1998-2023, 217 papers, bibliometrix). — [Conservation 5(4):67, DOI 10.3390/conservation5040067](https://doi.org/10.3390/conservation5040067)
- Bibliometric work on "smart farm" research trends. — [arXiv 2310.05926](https://arxiv.org/pdf/2310.05926)

**Diversification**
- 24% of global sugar crops are projected to go to ethanol by 2034 (OECD-FAO). — [OECD-FAO Sugar chapter](https://www.oecd.org/en/publications/2025/07/oecd-fao-agricultural-outlook-2025-2034_3eb15914/full-report/sugar_a824c3c3.html)
- India's sugar-to-ethanol share is projected at 22% by 2034. — [ChiniMandi](https://www.chinimandi.com/indias-ethanol-drive-expected-to-use-22-of-sugar-output-by-2034-oecd-fao-report/)
- Thailand: 97% of cane goes to sugar. One juice-ethanol plant serves bioplastics and industrial uses. — [USDA GAIN TH2026-0011](https://agriexchange.apeda.gov.in/MarketReport/1039705032026421145036177.pdf)
- Brazil's RenovaBio life-cycle data for cane ethanol has been evaluated with the GREET model. — [PMC10433513](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10433513/)

**Bonsucro**
- Outcome Report 2023-24 (published Feb 2025): certified cane area +26%. Worldwide table lists **2,007,670 certified ha** and **8.54 Mt certified sugar**, equal to **7.8% of global production**. The 2021-22 share was about 6.5%. — [Bonsucro Outcome Report 2023-2024 (Evidensia)](https://www.evidensia.eco/resources/outcome-report-2023-2024/)
- These figures conflict with a 2022-23 slide giving 2.36 Mha. — [GIB metrics PDF](https://innovationbridge.info/ibportal/sites/default/files/2025-11/gib-using-metrics-to-drive-sustainability.pdf)
- Bonsucro certification covers less than 20% of Brazil Centre-South output. — [NovaCana](https://www.novacana.com/noticias/cana-certificacao-bonsucro-nao-chega-a-20-do-total-produzido-centro-sul-220425)

**Carbon footprint of cane sugar**
- Eastern Thailand: **0.55 kg CO2e/kg sugar** (0.49 from cultivation, 0.06 from milling). Burning is about 19% of cultivation emissions. — [J. Cleaner Production, ScienceDirect S095965261100271X](https://www.sciencedirect.com/science/article/abs/pii/S095965261100271X)
- Southern Brazil: **0.241 kg CO2e/kg sugar**, with residue burning the largest source at 44%. — [Carbon Balance and Management 5:3 (2010)](https://cbmjournal.biomedcentral.com/articles/10.1186/1750-0680-5-3)
- Brazil Centre-South LCA: 234 g CO2e/kg sugar and 721 kJ/kg fossil energy. — [ResearchGate 230286251](https://www.researchgate.net/publication/230286251_Life_cycle_assessment_of_Brazilian_sugarcane_products_GHG_emissions_and_energy_use)
- Nigeria irrigated cane: up to 5.71 kg CO2e/kg sugar when reservoir emissions are included. This figure is highly allocation-dependent. — [Sustainability 12(24):10380](https://www.mdpi.com/2071-1050/12/24/10380)

### Inferences
- With green cane at 97%, Thai cane sugar's footprint should now sit below the 0.55 kg CO2e/kg estimate from about 2011, because burning was about 19% of cultivation emissions. This is a candidate for an updated LCA.
- Digital monitoring (burn detection, yield maps) is a natural evidence base for Bonsucro / carbon claims.

### Gaps
- No SAF (sugarcane alcohol-to-jet) project figures or bioelectricity export statistics were retrieved.
- No recent (2020+) cane sugar LCA meta-analysis was found; the cited footprints date from 2010-2012.
- No 2020-2026 bibliometric study specific to digital/remote sensing in sugarcane was found.
