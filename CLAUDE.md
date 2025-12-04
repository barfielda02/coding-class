# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains a three-part DCF (Discounted Cash Flow) valuation model for analyzing publicly traded companies. The project was originally developed in Google Colab notebooks and exported as Python files. The notebooks perform comprehensive financial analysis including WACC calculation, historical analysis, and final DCF valuation.

## Code Architecture

### Three-Part Model Structure

The codebase follows a sequential financial analysis workflow:

1. **Part 1 - WACC Calculation** (`copy_of_dcf1_wacc_autumn_barfield.py`)
   - Computes weighted average cost of capital using the formula: `WACC = w_E * k_E + w_D * k_D * (1-t)`
   - Fetches company data via `yfinance` to compute equity and debt weights
   - Calculates cost of equity using CAPM with OLS regression for beta estimation
   - Determines cost of debt using credit rating lookup tables from Damodaran
   - Incorporates FRED API for risk-free rate data

2. **Part 2 - Historical Analysis** (`copy_of_dcf2_historical_analysis_barfield2.py`)
   - Analyzes 4-5 years of historical financial data
   - Extracts and computes key metrics: revenue growth, EBIT growth, margins (gross, EBIT, EBITDA)
   - Calculates non-cash net working capital (NWC) and changes in NWC
   - Computes reinvestment metrics: CapEx, D&A, total reinvestment
   - Derives NOPAT and reinvestment rates for understanding capital efficiency

3. **Part 3 - DCF Model** (`dcf3_dcf_model_autumn_barfield.py`)
   - Creates forward-looking projections based on assumptions for revenue growth, margins, and reinvestment
   - Uses Last Twelve Months (LTM) data as starting point
   - Projects Free Cash Flow (FCF) over a defined time horizon
   - Discounts FCFs to present value using WACC
   - Computes terminal value using Gordon Growth Model
   - Derives model-implied share price and visualizes uncertainty range

### Data Sources and Dependencies

- **yfinance**: Primary data source for company financials (income statement, balance sheet, cash flow statement, market data)
- **FRED API**: Economic data, specifically 10-year Treasury yield for risk-free rate (requires API key stored in Google Colab userdata)
- **pandas/numpy**: Data manipulation and numerical computation
- **statsmodels**: OLS regression for beta calculation
- **matplotlib**: Visualization of historical prices vs. DCF valuation range

### Key Design Patterns

**Notebook Structure**: Each file follows a consistent pattern:
- Section 1: Imports and installs at the beginning
- Section 2: Inputs, assumptions, and parameters centralized at the top
- Section 3: Sequential calculations with no hardcoded values in the logic

**Scale Factor Pattern**: All financial values use a consistent `scale_factor = 1000000` to convert to millions for readability.

**Credit Spread Lookup**: Uses a list of dictionaries structure to map credit ratings to spreads, with a dedicated `get_credit_spread()` function that handles rating lookups and returns NaN with warnings if no match found.

**DataFrame Merging Strategy**: Extensively uses `.join()` operations with index-based alignment to combine data from different financial statements (income statement, balance sheet, cash flow).

## Running the Models

### Prerequisites

Install required packages:
```bash
pip install pandas numpy matplotlib statsmodels yfinance fredapi
```

### API Keys

**FRED API Key Required**: Parts 1 and 3 require a FRED API key for accessing Treasury yield data. In Google Colab, this is accessed via:
```python
from google.colab import userdata
fred = fredapi.Fred(api_key=userdata.get('FRED_APIKey'))
```

If running outside Colab, modify to use environment variables or direct key assignment.

### Execution Order

The notebooks are designed to run sequentially:
1. Run `copy_of_dcf1_wacc_autumn_barfield.py` first to compute WACC
2. Run `copy_of_dcf2_historical_analysis_barfield2.py` for historical context
3. Run `dcf3_dcf_model_autumn_barfield.py` for final valuation (uses WACC from Part 1)

**Note**: Part 3 currently hardcodes WACC values from Part 1 output. The notebooks are not currently set up to automatically pass data between them.

### Configurable Parameters

Key parameters to modify (at the top of each file):

**Part 1 (WACC)**:
- `ticker_symbol`: Company ticker (default: 'MSFT')
- `company_name`: Company name (default: "Microsoft")
- `firm_rating`: Credit rating (default: "Aaa/AAA")
- `index_symbol`: Market index for beta calculation (default: '^GSPC')
- `emrp`: Equity market risk premium (default: 0.05)
- `marg_tax_rate`: Marginal tax rate (default: 0.25)

**Part 2 (Historical)**:
- `ticker_symbol`: Company ticker (default: 'MSFT')
- `eff_tax_rate`: Effective tax rate (default: 0.19)

**Part 3 (DCF)**:
- `ticker_symbol`: Company ticker (default: 'MSFT')
- `ss_growth`: Terminal steady-state growth rate (default: 0.03)
- `growth_pattern`: List of annual revenue growth rates for projection period
- `reinv_rate_pattern`: List of reinvestment rates corresponding to each year
- `ebit_margin`: List of EBIT margins for each year
- `eff_tax_rate`: Effective tax rate (default: 0.19)
- `wacc`: Must be set from Part 1 output

## Important Implementation Notes

### Data Alignment and Timezone Handling

When working with yfinance data, ensure timezone-naive indexes for proper alignment:
```python
stock_data.index = stock_data.index.tz_localize(None)
index_data.index = index_data.index.tz_localize(None)
```

### Credit Spread Table Updates

The credit spread lookup table is sourced from Aswath Damodaran's website and should be periodically updated. The current version is from January 2025. To update, use the pattern described in the code comments with ChatGPT to reformat web data into the Python dictionary structure.

### LTM Calculation

Part 3 requires creating Last Twelve Months data by summing the most recent 4 quarters:
```python
ltm_data = ticker.quarterly_financials.T.sort_index().iloc[-4:]
ltm_revenue = ltm_data['Total Revenue'].sum()
```

### Assertion-Based Validation

The code uses assertions to ensure projection patterns match in length:
```python
assert len(growth_pattern) == len(reinv_rate_pattern), "Time patterns do not match"
```

### Financial Statement Column Names

Yahoo Finance column names can vary. Key mappings used:
- Revenue: `'Total Revenue'`
- EBIT: `'EBIT'`
- Gross Profit: `'Gross Profit'`
- Tax Rate: `'Tax Rate For Calcs'`
- Cash: `'Cash Cash Equivalents And Short Term Investments'`
- Current Debt: `'Current Debt And Capital Lease Obligation'`

### Beta Calculation

Beta is extracted from OLS regression results using:
```python
beta = model.params['Market']  # 'Market' is the column name from returns_df
```
The confidence interval for uncertainty analysis is accessed via:
```python
beta_ci = model.conf_int(alpha=0.05).loc['Market']
```

## Format and Display Settings

All files use consistent pandas display formatting:
```python
pd.set_option('display.float_format', lambda x: '{:.2f}'.format(x))
```

This ensures financial values display with commas and 2 decimal places for readability.
