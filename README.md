# DCF Valuation Suite

A comprehensive web-based application for performing Discounted Cash Flow (DCF) valuation analysis on publicly traded companies.

## Features

### 💰 WACC Calculator
Calculate the Weighted Average Cost of Capital for any publicly traded company.
- Real-time market data from Yahoo Finance
- Beta calculation using OLS regression (5-year monthly returns)
- Credit spread lookup (Damodaran ratings, January 2025)
- Sensitivity analysis with confidence intervals

### 📈 Historical Analysis
Analyze historical financial performance and key valuation metrics.
- Revenue and EBIT growth rates
- Gross, EBIT, and EBITDA margins
- Net Working Capital (NWC) analysis
- Reinvestment rate calculations
- Multi-year trend visualizations

### 🎯 DCF Model
Build a complete DCF model with projections and terminal value.
- Last Twelve Months (LTM) data as starting point
- Flexible projection horizon (5-15 years)
- Customizable revenue growth and reinvestment rates
- Terminal value using Gordon Growth Model
- Intrinsic share price calculation
- Sensitivity analysis across WACC scenarios

## Live Demo

[View the live app](your-app-url-here) *(will be added after deployment)*

## Installation

1. Clone this repository:
```bash
git clone https://github.com/your-username/dcf-valuation-suite.git
cd dcf-valuation-suite
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run dcf_app.py
```

The application will open in your default web browser at `http://localhost:8501`

## How to Use

1. **WACC Calculator**:
   - Enter ticker symbol and financial parameters
   - Click "Calculate WACC" to compute the discount rate
   - Review cost of equity, cost of debt, and WACC results

2. **Historical Analysis**:
   - Enter ticker symbol and effective tax rate
   - Click "Analyze Historical Data" to fetch financials
   - Review growth rates, margins, and reinvestment metrics

3. **DCF Model**:
   - First calculate WACC (it will auto-populate)
   - Configure projection assumptions in the sidebar
   - Click "Calculate DCF" to build the valuation model
   - Review intrinsic share price and sensitivity analysis

## Data Sources

- **Market Data**: Yahoo Finance (via yfinance library)
- **Credit Spreads**: Aswath Damodaran's rating table (January 2025)

## Technical Stack

- **Framework**: Streamlit
- **Data Processing**: pandas, numpy
- **Financial Data**: yfinance
- **Statistics**: statsmodels
- **Visualization**: matplotlib

## Requirements

See `requirements.txt` for complete list of dependencies.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Credit spread data from Professor Aswath Damodaran (NYU Stern)
- Market data provided by Yahoo Finance

## Author

Built with Streamlit and financial modeling best practices.
