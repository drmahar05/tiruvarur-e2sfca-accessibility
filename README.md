# Spatial accessibility to public primary healthcare and dental services in Tiruvarur district, Tamil Nadu: an E2SFCA analysis

## Overview
This repository contains the reproducible spatial epidemiology workflow for evaluating travel-time accessibility to public primary healthcare and dental services in **Tiruvarur district, Tamil Nadu, India**, using the **Enhanced Two-Step Floating Catchment Area (E2SFCA)** method.

- **Author:** Mahalakshmi Raja Gopala Santhana Krishnan, BDS
- **ORCID:** `0009-0008-9204-7020`
- **Preprint DOI (Zenodo):** `10.5281/zenodo.25438805`
- **License:** MIT License

## Methodology Summary
- **Spatial Unit:** 400 m hexagonal population grids (Kontur Population)
- **Road Network & Travel Time:** OpenStreetMap road network modeled via `OSMnx` and `NetworkX` with Gaussian distance-decay weights across travel-time catchment zones
- **Supply Data:** 61 public primary healthcare facilities within Tiruvarur district (11 coded with dental services), plus a **25 km surrounding buffer ring** to eliminate edge effects
- **Spatial Inequality & Clustering:** Global Moran's *I*, Local Indicators of Spatial Association (LISA), and Gini coefficients

## Key Findings (Ring-Inclusive Main Analysis)

| Metric | All Public Facilities (n = 61) | Dental-Coded Facilities (n = 11) |
| :--- | :---: | :---: |
| **Population > 15 min travel time** | 0.0% | 21.0% |
| **Global Moran's *I*** | 0.782 | 0.772 |
| **Gini Coefficient** | 0.064 | 0.077 |
| **Population in Low–Low Clusters** | 13.1% | 14.1% |
| **District-Only vs. Ring Rank Correlation** | 0.73 | 0.58 |

## Repository Structure
- `e2sfca_tiruvarur.py` — Main Python pipeline for road-network routing, E2SFCA accessibility scoring, LISA clustering, and Gini inequality analysis.
- `requirements.txt` — Python package dependencies.

## Citation
If you use this code or methodology, please cite the accompanying preprint:

> Raja Gopala Santhana Krishnan, M. (2026). *Spatial accessibility to public primary healthcare and dental services in Tiruvarur district, Tamil Nadu: an E2SFCA analysis*. Zenodo. DOI: 10.5281/zenodo.25438805

