# Third-party notices

## Distributed experimental data

`fit/data_expansion/releases/sound2023_v1/fit_candidates.csv` contains 143 records taken from Table 1 of Ahmed El Hawary and Karsten Meier, “Highly Accurate Densities and Isobaric and Isochoric Heat Capacities of Compressed Liquid Water Derived from New Speed of Sound Measurements,” *International Journal of Thermophysics* **44**, 180 (2023). The data were transcribed to CSV, pressure was converted from MPa to Pa, and row identifiers and uncertainty metadata were added. The adjacent manifest records the table's SHA-256. This extract is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Article and rights statement](https://link.springer.com/article/10.1007/s10765-023-03276-1#rightslink)

## External data sources

| Source | How to use it |
| --- | --- |
| ThermoML Archive | NIST makes archive files available with the permission of cooperating publishers. Check the relevant terms for the material you obtain before redistribution. [Archive](https://www.nist.gov/mml/acmd/trc/thermoml) · [NIST data policy](https://www.nist.gov/open/license) |
| NIST Chemistry WebBook | Consult the product and source terms, then import the data locally. [Chemistry WebBook](https://webbook.nist.gov/chemistry/) |
| IAPWS-95 development and comparison data | Follow the upstream README and retain source and data-role metadata. [IAPWS data page](https://iapws.org/technical-guidance/newform/95data) |
| Argon Burnett data and other journal tables | Check the source's terms and record permission before redistributing a transcribed table. [Blancett et al.](https://doi.org/10.1016/0031-8914(70)90101-1) |
| HEOS calculation grids | CoolProp can generate reference values at runtime. Label them as calculated references. [CoolProp license](https://github.com/CoolProp/CoolProp/blob/master/LICENSE) |

## Runtime dependencies

Libraries installed through `requirements.txt` retain their upstream licenses. The Plotly.js bundled into generated reports carries its original notice. The synthetic example generates its observations from a defined analytical equation. The project's MIT license governs project-owned code and documentation.
