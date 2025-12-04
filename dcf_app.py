"""
DCF Valuation Suite - Streamlit Application
Complete suite for Discounted Cash Flow Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import statsmodels.api as sm

# Set page configuration
st.set_page_config(
    page_title="DCF Valuation Suite",
    page_icon="📊",
    layout="wide"
)

# Credit spread lookup table (Updated January 2025 - Damodaran)
CREDIT_SPREADS = [
    {"GreaterThan": -100000, "LessThan": 0.199999, "Rating": "D2/D", "Spread": 19.00},
    {"GreaterThan": 0.2, "LessThan": 0.649999, "Rating": "C2/C", "Spread": 15.50},
    {"GreaterThan": 0.65, "LessThan": 0.799999, "Rating": "Ca2/CC", "Spread": 10.10},
    {"GreaterThan": 0.8, "LessThan": 1.249999, "Rating": "Caa/CCC", "Spread": 7.28},
    {"GreaterThan": 1.25, "LessThan": 1.499999, "Rating": "B3/B-", "Spread": 4.42},
    {"GreaterThan": 1.5, "LessThan": 1.749999, "Rating": "B2/B", "Spread": 3.00},
    {"GreaterThan": 1.75, "LessThan": 1.999999, "Rating": "B1/B+", "Spread": 2.61},
    {"GreaterThan": 2.0, "LessThan": 2.249999, "Rating": "Ba2/BB", "Spread": 1.83},
    {"GreaterThan": 2.25, "LessThan": 2.499999, "Rating": "Ba1/BB+", "Spread": 1.55},
    {"GreaterThan": 2.5, "LessThan": 2.999999, "Rating": "Baa2/BBB", "Spread": 1.20},
    {"GreaterThan": 3.0, "LessThan": 4.249999, "Rating": "A3/A-", "Spread": 0.95},
    {"GreaterThan": 4.25, "LessThan": 5.499999, "Rating": "A2/A", "Spread": 0.85},
    {"GreaterThan": 5.5, "LessThan": 6.499999, "Rating": "A1/A+", "Spread": 0.77},
    {"GreaterThan": 6.5, "LessThan": 8.499999, "Rating": "Aa2/AA", "Spread": 0.60},
    {"GreaterThan": 8.5, "LessThan": 100000, "Rating": "Aaa/AAA", "Spread": 0.45}
]

# ==================== UTILITY FUNCTIONS ====================

def get_credit_spread(rating, credit_spreads):
    """Returns the credit spread for a given credit rating."""
    for item in credit_spreads:
        if item["Rating"] == rating:
            return item["Spread"] / 100
    st.warning(f"⚠️ No spread found for rating '{rating}'")
    return np.nan

def fetch_company_data_wacc(ticker_symbol, index_symbol):
    """Fetch company financial data for WACC calculation."""
    try:
        ticker = yf.Ticker(ticker_symbol)
        info = ticker.info

        market_cap = info.get('marketCap', None)
        total_debt = info.get('totalDebt', None)
        company_name = info.get('longName', ticker_symbol)

        if market_cap is None or total_debt is None:
            return None

        # Download 5 years of monthly data for beta calculation
        stock_data = ticker.history(period="5y", interval="1mo")['Close']
        index_data = yf.download(index_symbol, period="5y", interval="1mo", progress=False)['Close']

        stock_data.index = stock_data.index.tz_localize(None)
        index_data.index = index_data.index.tz_localize(None)

        stock_returns = stock_data.pct_change().dropna()
        index_returns = index_data.pct_change().dropna()

        returns_df = pd.concat([stock_returns, index_returns], axis=1, join="inner")
        returns_df.columns = ['Stock', 'Market']
        returns_df.dropna(inplace=True)

        return {
            'company_name': company_name,
            'market_cap': market_cap,
            'total_debt': total_debt,
            'returns_df': returns_df
        }
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return None

def calculate_beta(returns_df):
    """Calculate beta using OLS regression."""
    X = sm.add_constant(returns_df['Market'])
    y = returns_df['Stock']
    model = sm.OLS(y, X).fit()

    beta = model.params['Market']
    beta_ci = model.conf_int(alpha=0.05).loc['Market']

    return {
        'beta': beta,
        'beta_lower': beta_ci[0],
        'beta_upper': beta_ci[1],
        'r_squared': model.rsquared,
        'model': model
    }

def calculate_wacc(w_E, w_D, cost_of_equity, cost_of_debt, tax_rate):
    """Calculate WACC."""
    return (w_E * cost_of_equity) + (w_D * cost_of_debt * (1 - tax_rate))

def fetch_historical_data(ticker_symbol, eff_tax_rate):
    """Fetch historical financial data for analysis."""
    try:
        ticker = yf.Ticker(ticker_symbol)
        scale_factor = 1_000_000

        # Get income statement
        income_stmt = ticker.financials.T.sort_index()

        # Get balance sheet
        balance_sheet = ticker.balance_sheet.T.sort_index()

        # Get cash flow statement
        cash_flow = ticker.cashflow.T.sort_index()

        # Calculate margins and growth rates
        income_stmt['Gross Margin'] = income_stmt['Gross Profit'] / income_stmt['Total Revenue']
        income_stmt['EBIT Margin'] = income_stmt['EBIT'] / income_stmt['Total Revenue']
        income_stmt['Revenue Growth'] = income_stmt['Total Revenue'].pct_change()
        income_stmt['EBIT Growth'] = income_stmt['EBIT'].pct_change()

        # Calculate NWC
        balance_sheet['Adj Current Assets'] = balance_sheet['Current Assets'] - balance_sheet['Cash Cash Equivalents And Short Term Investments']
        balance_sheet['Adj Current Liabilities'] = balance_sheet['Current Liabilities'] - balance_sheet['Current Debt And Capital Lease Obligation']
        balance_sheet['NWC'] = balance_sheet['Adj Current Assets'] - balance_sheet['Adj Current Liabilities']
        balance_sheet['Change in NWC'] = balance_sheet['NWC'].diff()

        # Calculate reinvestment
        capex_col = 'Capital Expenditure'
        da_col = 'Depreciation And Amortization'

        merged_ops = cash_flow[[capex_col, da_col]].join(
            balance_sheet[['Change in NWC']],
            how='inner'
        )

        merged_ops['CapEx_Positive'] = -merged_ops['Capital Expenditure']
        merged_ops['Reinvestment'] = (
            merged_ops['CapEx_Positive']
            - merged_ops['Depreciation And Amortization']
            + merged_ops['Change in NWC']
        )

        # Calculate NOPAT
        income_stmt['NOPAT'] = income_stmt['EBIT'] * (1 - income_stmt['Tax Rate For Calcs'])

        # Merge for reinvestment rate
        analysis_df = income_stmt[['Total Revenue', 'EBIT', 'Revenue Growth', 'EBIT Growth',
                                   'Gross Margin', 'EBIT Margin', 'NOPAT']].join(
            merged_ops[['Reinvestment']],
            how='inner'
        )

        analysis_df['Reinvestment Rate'] = analysis_df['Reinvestment'] / analysis_df['NOPAT']

        # Calculate EBITDA
        income_stmt['D_and_A_from_CF'] = cash_flow['Depreciation And Amortization']
        income_stmt['EBITDA'] = income_stmt['EBIT'] + income_stmt['D_and_A_from_CF']
        income_stmt['EBITDA Margin'] = income_stmt['EBITDA'] / income_stmt['Total Revenue']

        # Scale only dollar columns, not ratios/percentages
        analysis_df_scaled = analysis_df.copy()
        analysis_df_scaled['Total Revenue'] = analysis_df_scaled['Total Revenue'] / scale_factor
        analysis_df_scaled['EBIT'] = analysis_df_scaled['EBIT'] / scale_factor
        analysis_df_scaled['NOPAT'] = analysis_df_scaled['NOPAT'] / scale_factor
        analysis_df_scaled['Reinvestment'] = analysis_df_scaled['Reinvestment'] / scale_factor

        return {
            'analysis_df': analysis_df_scaled,
            'income_stmt': income_stmt,
            'balance_sheet': balance_sheet,
            'cash_flow': cash_flow,
            'scale_factor': scale_factor
        }
    except Exception as e:
        st.error(f"Error fetching historical data: {str(e)}")
        return None

# ==================== HOME PAGE ====================

def render_home():
    st.title("📊 DCF Valuation Suite")
    st.markdown("### Complete Discounted Cash Flow Analysis Platform")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        #### 💰 WACC Calculator
        Calculate the Weighted Average Cost of Capital for any publicly traded company.

        **Features:**
        - Real-time market data
        - Beta calculation with regression
        - Credit spread lookup
        - Sensitivity analysis
        """)

    with col2:
        st.markdown("""
        #### 📈 Historical Analysis
        Analyze historical financial performance and key valuation metrics.

        **Features:**
        - Growth rates and margins
        - Reinvestment analysis
        - NOPAT and FCF metrics
        - Multi-year trends
        """)

    with col3:
        st.markdown("""
        #### 🎯 DCF Model
        Build a complete DCF model with projections and terminal value.

        **Features:**
        - Revenue projections
        - Free cash flow forecasting
        - Terminal value calculation
        - Share price estimation
        """)

    st.markdown("---")
    st.markdown("""
    ### How to Use
    1. Select a tab above to access different valuation tools
    2. Enter a ticker symbol for the company you want to analyze
    3. Configure parameters in the sidebar
    4. Click the calculate button to run the analysis

    ### About This Tool
    This application implements the three-part DCF valuation framework:
    - **Part 1:** Compute WACC to determine the discount rate
    - **Part 2:** Analyze historical financials to understand trends
    - **Part 3:** Project future cash flows and estimate intrinsic value

    All data is fetched in real-time from Yahoo Finance.
    """)

# ==================== WACC CALCULATOR ====================

def render_wacc():
    st.header("💰 WACC Calculator")

    # Sidebar inputs
    st.sidebar.header("WACC Parameters")
    ticker_symbol = st.sidebar.text_input("Ticker Symbol", value="MSFT").upper()

    rf = st.sidebar.number_input("Risk-Free Rate (%)", min_value=0.0, max_value=20.0, value=4.5, step=0.1) / 100
    emrp = st.sidebar.number_input("Equity Market Risk Premium (%)", min_value=0.0, max_value=20.0, value=5.0, step=0.1) / 100
    firm_rating = st.sidebar.text_input("Firm Credit Rating", value="Aaa/AAA")
    marg_tax_rate = st.sidebar.number_input("Marginal Tax Rate (%)", min_value=0.0, max_value=100.0, value=25.0, step=1.0) / 100

    index_options = {"S&P 500": "^GSPC", "Dow Jones": "^DJI", "NASDAQ": "^IXIC", "Russell 2000": "^RUT"}
    index_name = st.sidebar.selectbox("Market Index for Beta", list(index_options.keys()))
    index_symbol = index_options[index_name]

    if st.sidebar.button("Calculate WACC", type="primary"):
        with st.spinner(f"Fetching data for {ticker_symbol}..."):
            data = fetch_company_data_wacc(ticker_symbol, index_symbol)

        if data is not None:
            st.session_state['wacc_data'] = data
            st.session_state['wacc_params'] = {
                'rf': rf, 'emrp': emrp, 'firm_rating': firm_rating,
                'marg_tax_rate': marg_tax_rate, 'index_name': index_name,
                'ticker_symbol': ticker_symbol
            }

    if 'wacc_data' in st.session_state:
        data = st.session_state['wacc_data']
        params = st.session_state['wacc_params']
        scale_factor = 1_000_000

        st.subheader("🏢 Company Data")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Company", data['company_name'])
        with col2:
            st.metric("Market Cap", f"${data['market_cap']/scale_factor:,.2f}M")
        with col3:
            st.metric("Total Debt", f"${data['total_debt']/scale_factor:,.2f}M")

        w_E = data['market_cap'] / (data['market_cap'] + data['total_debt'])
        w_D = data['total_debt'] / (data['market_cap'] + data['total_debt'])

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Equity Weight (w_E)", f"{w_E:.2%}")
        with col2:
            st.metric("Debt Weight (w_D)", f"{w_D:.2%}")

        st.subheader("📈 Cost of Equity")
        beta_results = calculate_beta(data['returns_df'])

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Beta (β)", f"{beta_results['beta']:.3f}")
        with col2:
            st.metric("R-squared", f"{beta_results['r_squared']:.3f}")
        with col3:
            cost_of_equity = params['rf'] + beta_results['beta'] * params['emrp']
            st.metric("Cost of Equity (k_E)", f"{cost_of_equity:.2%}")

        with st.expander("📊 Beta Confidence Interval (95%)"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Lower CI", f"{beta_results['beta_lower']:.3f}")
            with col2:
                st.metric("Estimate", f"{beta_results['beta']:.3f}")
            with col3:
                st.metric("Upper CI", f"{beta_results['beta_upper']:.3f}")

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(data['returns_df']['Market'], data['returns_df']['Stock'], alpha=0.5)
            X = data['returns_df']['Market']
            y_pred = beta_results['beta'] * X + beta_results['model'].params['const']
            ax.plot(X, y_pred, 'r-', linewidth=2, label=f'β = {beta_results["beta"]:.3f}')
            ax.set_xlabel(f'{params["index_name"]} Returns')
            ax.set_ylabel(f'{params["ticker_symbol"]} Returns')
            ax.set_title(f'{params["ticker_symbol"]} vs {params["index_name"]} - Beta Regression')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        st.subheader("💳 Cost of Debt")
        credit_spread = get_credit_spread(params['firm_rating'], CREDIT_SPREADS)

        if not np.isnan(credit_spread):
            cost_of_debt = params['rf'] + credit_spread

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Credit Rating", params['firm_rating'])
            with col2:
                st.metric("Credit Spread", f"{credit_spread:.2%}")
            with col3:
                st.metric("Cost of Debt (k_D)", f"{cost_of_debt:.2%}")

            st.subheader("🎯 WACC Result")
            wacc = calculate_wacc(w_E, w_D, cost_of_equity, cost_of_debt, params['marg_tax_rate'])

            st.markdown(f"""
            <div style="background-color: #1f77b4; padding: 30px; border-radius: 10px; text-align: center;">
                <h1 style="color: white; margin: 0;">WACC = {wacc:.2%}</h1>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.markdown(f"""
            **Formula:** WACC = w_E × k_E + w_D × k_D × (1-t)

            **Calculation:**
            - WACC = {w_E:.4f} × {cost_of_equity:.4f} + {w_D:.4f} × {cost_of_debt:.4f} × (1 - {params['marg_tax_rate']:.2f})
            - WACC = {w_E * cost_of_equity:.4f} + {w_D * cost_of_debt * (1 - params['marg_tax_rate']):.4f}
            - WACC = **{wacc:.2%}**
            """)

            st.subheader("📊 WACC Sensitivity to Beta Uncertainty")
            cost_of_equity_lower = params['rf'] + beta_results['beta_lower'] * params['emrp']
            cost_of_equity_upper = params['rf'] + beta_results['beta_upper'] * params['emrp']

            wacc_lower = calculate_wacc(w_E, w_D, cost_of_equity_lower, cost_of_debt, params['marg_tax_rate'])
            wacc_upper = calculate_wacc(w_E, w_D, cost_of_equity_upper, cost_of_debt, params['marg_tax_rate'])

            wacc_df = pd.DataFrame({
                'Scenario': ['Lower CI (95%)', 'Estimate', 'Upper CI (95%)'],
                'Beta': [beta_results['beta_lower'], beta_results['beta'], beta_results['beta_upper']],
                'Cost of Equity': [f"{cost_of_equity_lower:.2%}", f"{cost_of_equity:.2%}", f"{cost_of_equity_upper:.2%}"],
                'WACC': [f"{wacc_lower:.2%}", f"{wacc:.2%}", f"{wacc_upper:.2%}"]
            })

            st.dataframe(wacc_df, use_container_width=True, hide_index=True)

            # Store WACC results for use in DCF Model
            st.session_state['wacc_results'] = {
                'wacc_lower': wacc_lower,
                'wacc_estimate': wacc,
                'wacc_upper': wacc_upper,
                'ticker_symbol': params['ticker_symbol']
            }
    else:
        st.info("👈 Enter parameters in the sidebar and click 'Calculate WACC' to begin analysis.")

# ==================== HISTORICAL ANALYSIS ====================

def render_historical():
    st.header("📈 Historical Analysis")

    st.sidebar.header("Historical Analysis Parameters")
    ticker_symbol = st.sidebar.text_input("Ticker Symbol", value="MSFT", key="hist_ticker").upper()
    eff_tax_rate = st.sidebar.number_input("Effective Tax Rate (%)", min_value=0.0, max_value=100.0, value=19.0, step=1.0) / 100

    if st.sidebar.button("Analyze Historical Data", type="primary"):
        with st.spinner(f"Fetching historical data for {ticker_symbol}..."):
            data = fetch_historical_data(ticker_symbol, eff_tax_rate)

        if data is not None:
            st.session_state['hist_data'] = data
            st.session_state['hist_ticker_stored'] = ticker_symbol

    if 'hist_data' in st.session_state:
        data = st.session_state['hist_data']
        ticker_symbol = st.session_state['hist_ticker_stored']

        st.subheader(f"📊 Key Metrics for {ticker_symbol}")

        # Display main analysis dataframe
        display_df = data['analysis_df'].copy()
        display_df.index = display_df.index.strftime('%Y')

        st.markdown("### Financial Performance (Values in $M)")

        metrics_display = display_df[['Total Revenue', 'EBIT', 'NOPAT', 'Reinvestment']].copy()
        st.dataframe(metrics_display.style.format("{:,.2f}"), use_container_width=True)

        st.markdown("### Growth Rates and Margins")
        ratios_display = display_df[['Revenue Growth', 'EBIT Growth', 'Gross Margin', 'EBIT Margin', 'Reinvestment Rate']].copy()

        # Format percentages
        for col in ratios_display.columns:
            ratios_display[col] = ratios_display[col].apply(lambda x: f"{x:.2%}" if not pd.isna(x) else "N/A")

        st.dataframe(ratios_display, use_container_width=True)

        # Charts
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Revenue and EBIT Trend")
            fig, ax = plt.subplots(figsize=(10, 6))
            years = [idx.year for idx in data['analysis_df'].index]
            ax.plot(years, data['analysis_df']['Total Revenue'], marker='o', label='Revenue', linewidth=2)
            ax.plot(years, data['analysis_df']['EBIT'], marker='s', label='EBIT', linewidth=2)
            ax.set_xlabel('Year')
            ax.set_ylabel('Amount ($M)')
            ax.set_title('Revenue and EBIT Over Time')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        with col2:
            st.markdown("#### Margins Over Time")
            fig, ax = plt.subplots(figsize=(10, 6))

            # Get numeric values for margins
            gross_margins = data['analysis_df']['Gross Margin'].dropna()
            ebit_margins = data['analysis_df']['EBIT Margin'].dropna()

            years_gm = [idx.year for idx in gross_margins.index]
            years_em = [idx.year for idx in ebit_margins.index]

            ax.plot(years_gm, gross_margins, marker='o', label='Gross Margin', linewidth=2)
            ax.plot(years_em, ebit_margins, marker='s', label='EBIT Margin', linewidth=2)
            ax.set_xlabel('Year')
            ax.set_ylabel('Margin (%)')
            ax.set_title('Profit Margins Over Time')
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        # EBITDA Analysis
        st.markdown("### EBITDA Analysis")
        ebitda_df = data['income_stmt'][['EBITDA Margin']].copy()
        ebitda_df.index = ebitda_df.index.strftime('%Y')
        ebitda_display = ebitda_df.copy()
        ebitda_display['EBITDA Margin'] = ebitda_display['EBITDA Margin'].apply(lambda x: f"{x:.2%}" if not pd.isna(x) else "N/A")
        st.dataframe(ebitda_display, use_container_width=True)

        # Summary statistics
        st.markdown("### Summary Statistics")
        col1, col2, col3 = st.columns(3)

        with col1:
            avg_rev_growth = data['analysis_df']['Revenue Growth'].mean()
            st.metric("Avg Revenue Growth", f"{avg_rev_growth:.2%}" if not pd.isna(avg_rev_growth) else "N/A")

        with col2:
            avg_ebit_margin = data['analysis_df']['EBIT Margin'].mean()
            st.metric("Avg EBIT Margin", f"{avg_ebit_margin:.2%}" if not pd.isna(avg_ebit_margin) else "N/A")

        with col3:
            avg_reinv_rate = data['analysis_df']['Reinvestment Rate'].mean()
            st.metric("Avg Reinvestment Rate", f"{avg_reinv_rate:.2%}" if not pd.isna(avg_reinv_rate) else "N/A")
    else:
        st.info("👈 Enter a ticker symbol in the sidebar and click 'Analyze Historical Data' to begin.")

# ==================== DCF MODEL ====================

def fetch_ltm_data(ticker_symbol):
    """Fetch Last Twelve Months data."""
    try:
        ticker = yf.Ticker(ticker_symbol)
        ltm_data = ticker.quarterly_financials.T.sort_index().iloc[-4:]
        ltm_revenue = ltm_data['Total Revenue'].sum()
        most_recent_date = ltm_data.index[-1]

        shares_outstanding = ticker.info.get('sharesOutstanding', None)
        total_debt = ticker.info.get('totalDebt', None)
        total_cash = ticker.info.get('totalCash', None)

        return {
            'ltm_revenue': ltm_revenue,
            'most_recent_date': most_recent_date,
            'shares_outstanding': shares_outstanding,
            'total_debt': total_debt,
            'total_cash': total_cash
        }
    except Exception as e:
        st.error(f"Error fetching LTM data: {str(e)}")
        return None

def render_dcf():
    st.header("🎯 DCF Model")

    st.sidebar.header("DCF Model Parameters")
    ticker_symbol = st.sidebar.text_input("Ticker Symbol", value="MSFT", key="dcf_ticker").upper()

    # Projection assumptions
    st.sidebar.subheader("Projection Assumptions")

    # Allow user to set number of years
    time_horizon = st.sidebar.slider("Projection Years", min_value=5, max_value=15, value=10)

    # Growth pattern
    st.sidebar.markdown("**Revenue Growth Pattern (%)**")
    default_growth = [20, 15, 15, 15, 10, 10, 10, 8, 8, 6][:time_horizon]

    growth_pattern = []
    cols = st.sidebar.columns(2)
    for i in range(time_horizon):
        with cols[i % 2]:
            val = st.number_input(
                f"Year {i+1}",
                min_value=0.0,
                max_value=100.0,
                value=float(default_growth[i]) if i < len(default_growth) else 5.0,
                step=1.0,
                key=f"growth_{i}"
            ) / 100
            growth_pattern.append(val)

    # EBIT Margin
    st.sidebar.markdown("**EBIT Margin (%)**")
    ebit_margin_input = st.sidebar.number_input(
        "Constant EBIT Margin",
        min_value=0.0,
        max_value=100.0,
        value=46.0,
        step=1.0
    ) / 100
    ebit_margin = [ebit_margin_input] * time_horizon

    # Reinvestment Rate
    st.sidebar.markdown("**Reinvestment Rate Pattern (%)**")
    default_reinv = [40, 40, 30, 20, 20, 20, 20, 20, 20, 20][:time_horizon]

    reinv_rate_pattern = []
    cols = st.sidebar.columns(2)
    for i in range(time_horizon):
        with cols[i % 2]:
            val = st.number_input(
                f"Year {i+1}",
                min_value=0.0,
                max_value=100.0,
                value=float(default_reinv[i]) if i < len(default_reinv) else 20.0,
                step=1.0,
                key=f"reinv_{i}"
            ) / 100
            reinv_rate_pattern.append(val)

    # Other parameters
    eff_tax_rate = st.sidebar.number_input(
        "Effective Tax Rate (%)",
        min_value=0.0,
        max_value=100.0,
        value=19.0,
        step=1.0
    ) / 100

    ss_growth = st.sidebar.number_input(
        "Terminal Growth Rate (%)",
        min_value=0.0,
        max_value=10.0,
        value=3.0,
        step=0.5
    ) / 100

    # Check if WACC has been calculated
    st.sidebar.markdown("---")
    st.sidebar.markdown("**WACC Values**")

    if 'wacc_results' in st.session_state:
        wacc_res = st.session_state['wacc_results']
        st.sidebar.success(f"✓ Using WACC from WACC Calculator ({wacc_res['ticker_symbol']})")
        st.sidebar.metric("WACC Lower CI", f"{wacc_res['wacc_lower']:.2%}")
        st.sidebar.metric("WACC Estimate", f"{wacc_res['wacc_estimate']:.2%}")
        st.sidebar.metric("WACC Upper CI", f"{wacc_res['wacc_upper']:.2%}")

        wacc_lower = wacc_res['wacc_lower']
        wacc_estimate = wacc_res['wacc_estimate']
        wacc_upper = wacc_res['wacc_upper']
    else:
        st.sidebar.warning("⚠️ Please calculate WACC first in the WACC Calculator tab")
        wacc_lower = 0.08
        wacc_estimate = 0.10
        wacc_upper = 0.12

    if st.sidebar.button("Calculate DCF", type="primary"):
        with st.spinner(f"Building DCF model for {ticker_symbol}..."):
            ltm_data = fetch_ltm_data(ticker_symbol)

        if ltm_data is not None:
            st.session_state['dcf_data'] = ltm_data
            st.session_state['dcf_params'] = {
                'ticker_symbol': ticker_symbol,
                'growth_pattern': growth_pattern,
                'ebit_margin': ebit_margin,
                'reinv_rate_pattern': reinv_rate_pattern,
                'eff_tax_rate': eff_tax_rate,
                'ss_growth': ss_growth,
                'wacc_lower': wacc_lower,
                'wacc_estimate': wacc_estimate,
                'wacc_upper': wacc_upper,
                'time_horizon': time_horizon
            }

    if 'dcf_data' in st.session_state:
        ltm_data = st.session_state['dcf_data']
        params = st.session_state['dcf_params']
        scale_factor = 1_000_000

        # Display LTM data
        st.subheader("📊 Starting Point - Last Twelve Months (LTM)")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("LTM Revenue", f"${ltm_data['ltm_revenue']/scale_factor:,.2f}M")
        with col2:
            st.metric("Shares Outstanding", f"{ltm_data['shares_outstanding']/scale_factor:,.2f}M")
        with col3:
            st.metric("Most Recent Date", ltm_data['most_recent_date'].strftime('%Y-%m-%d'))

        # Build projections
        st.subheader("📈 Projections")

        # Create date range for projections
        freq_dict = {1:'YE-JAN',2:'YE-FEB',3:'YE-MAR',4:'YE-APR',5:'YE-MAY',6:'YE-JUN',
                     7:'YE-JUL',8:'YE-AUG',9:'YE-SEP',10:'YE-OCT',11:'YE-NOV',12:'YE-DEC'}
        freq = freq_dict[ltm_data['most_recent_date'].month]
        new_dates = pd.date_range(start=ltm_data['most_recent_date'], periods=params['time_horizon']+1, freq=freq)
        projection_index = new_dates[1:]

        # Build projection dataframe
        proj_df = pd.DataFrame({
            'Date': projection_index,
            'Revenue Growth': params['growth_pattern'],
            'EBIT Margin': params['ebit_margin'],
            'Reinvestment Rate': params['reinv_rate_pattern']
        })
        proj_df.set_index('Date', inplace=True)

        # Project revenues
        revenues = []
        rev_t = ltm_data['ltm_revenue']
        for g in proj_df['Revenue Growth']:
            rev_t = rev_t * (1 + g)
            revenues.append(rev_t)

        proj_df['Revenue ($M)'] = [r / scale_factor for r in revenues]
        proj_df['EBIT ($M)'] = proj_df['Revenue ($M)'] * proj_df['EBIT Margin']
        proj_df['NOPAT ($M)'] = proj_df['EBIT ($M)'] * (1 - params['eff_tax_rate'])
        proj_df['Reinvestment ($M)'] = proj_df['NOPAT ($M)'] * proj_df['Reinvestment Rate']
        proj_df['FCF ($M)'] = proj_df['NOPAT ($M)'] - proj_df['Reinvestment ($M)']

        # Display projections
        display_proj = proj_df.copy()
        display_proj.index = display_proj.index.strftime('%Y')

        st.dataframe(display_proj.style.format({
            'Revenue Growth': '{:.1%}',
            'EBIT Margin': '{:.1%}',
            'Reinvestment Rate': '{:.1%}',
            'Revenue ($M)': '{:,.2f}',
            'EBIT ($M)': '{:,.2f}',
            'NOPAT ($M)': '{:,.2f}',
            'Reinvestment ($M)': '{:,.2f}',
            'FCF ($M)': '{:,.2f}'
        }), use_container_width=True)

        # Discount FCF
        st.subheader("💰 Discounted Cash Flows")

        years = range(1, len(proj_df) + 1)
        discount_factors = [1 / ((1 + params['wacc_estimate']) ** y) for y in years]
        proj_df['Discount Factor'] = discount_factors
        proj_df['PV of FCF ($M)'] = proj_df['FCF ($M)'] * proj_df['Discount Factor']

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Sum of PV FCF", f"${proj_df['PV of FCF ($M)'].sum():,.2f}M")

        # Terminal Value
        final_fcf = proj_df['FCF ($M)'].iloc[-1]
        terminal_value = final_fcf * (1 + params['ss_growth']) / (params['wacc_estimate'] - params['ss_growth'])
        pv_terminal = terminal_value / ((1 + params['wacc_estimate']) ** params['time_horizon'])

        with col2:
            st.metric("PV of Terminal Value", f"${pv_terminal:,.2f}M")

        # Firm Value and Share Price
        st.subheader("🎯 Valuation Results")

        firm_value = proj_df['PV of FCF ($M)'].sum() + pv_terminal

        st.markdown(f"""
        **Firm Value Calculation:**
        - PV of FCF (Years 1-{params['time_horizon']}): ${proj_df['PV of FCF ($M)'].sum():,.2f}M
        - PV of Terminal Value: ${pv_terminal:,.2f}M
        - **Total Firm Value: ${firm_value:,.2f}M**
        """)

        # Calculate equity value
        equity_value = (firm_value * scale_factor - ltm_data['total_debt'] + ltm_data['total_cash']) / ltm_data['shares_outstanding']

        st.markdown(f"""
        <div style="background-color: #2ecc71; padding: 30px; border-radius: 10px; text-align: center;">
            <h1 style="color: white; margin: 0;">Share Price = ${equity_value:.2f}</h1>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        **Share Price Calculation:**
        - Firm Value: ${firm_value:,.2f}M
        - Less: Total Debt: ${ltm_data['total_debt']/scale_factor:,.2f}M
        - Plus: Total Cash: ${ltm_data['total_cash']/scale_factor:,.2f}M
        - Equity Value: ${(firm_value * scale_factor - ltm_data['total_debt'] + ltm_data['total_cash'])/scale_factor:,.2f}M
        - Shares Outstanding: {ltm_data['shares_outstanding']/scale_factor:,.2f}M
        - **Share Price: ${equity_value:.2f}**
        """)

        # Sensitivity Analysis
        st.subheader("📊 Sensitivity Analysis - WACC Scenarios")

        share_prices = []
        wacc_scenarios = [
            ('Lower CI (95%)', params['wacc_lower']),
            ('Estimate', params['wacc_estimate']),
            ('Upper CI (95%)', params['wacc_upper'])
        ]

        for scenario_name, wacc in wacc_scenarios:
            # Recalculate with different WACC
            discount_factors_scenario = [1 / ((1 + wacc) ** y) for y in years]
            pv_fcfs = [fcf * df for fcf, df in zip(proj_df['FCF ($M)'], discount_factors_scenario)]
            pv_tv_scenario = (final_fcf * (1 + params['ss_growth']) / (wacc - params['ss_growth'])) / ((1 + wacc) ** params['time_horizon'])
            firm_value_scenario = sum(pv_fcfs) + pv_tv_scenario
            share_price_scenario = (firm_value_scenario * scale_factor - ltm_data['total_debt'] + ltm_data['total_cash']) / ltm_data['shares_outstanding']
            share_prices.append(share_price_scenario)

        sensitivity_df = pd.DataFrame({
            'Scenario': [s[0] for s in wacc_scenarios],
            'WACC': [f"{s[1]:.2%}" for s in wacc_scenarios],
            'Share Price': [f"${p:.2f}" for p in share_prices]
        })

        st.dataframe(sensitivity_df, use_container_width=True, hide_index=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Lower Bound", f"${share_prices[0]:.2f}")
        with col2:
            st.metric("Estimate", f"${share_prices[1]:.2f}", help="Based on estimated WACC")
        with col3:
            st.metric("Upper Bound", f"${share_prices[2]:.2f}")

        # Visualization
        st.subheader("📈 Historical Price vs DCF Valuation")

        try:
            ticker = yf.Ticker(params['ticker_symbol'])
            historical_data = ticker.history(period="1y")
            close_prices = historical_data['Close']

            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(close_prices.index, close_prices, label=f'{params["ticker_symbol"]} Actual Price', color='blue', linewidth=2)

            # Plot DCF estimates as horizontal lines
            ax.axhline(y=share_prices[1], color='green', linestyle='--', linewidth=2, label='DCF Estimate')
            ax.axhline(y=share_prices[2], color='orange', linestyle='--', linewidth=1.5, label='DCF Upper CI')
            ax.axhline(y=share_prices[0], color='red', linestyle='--', linewidth=1.5, label='DCF Lower CI')

            # Shade valuation range
            ax.fill_between(close_prices.index, share_prices[0], share_prices[2],
                           color='orange', alpha=0.1, label='DCF Valuation Range')

            ax.set_title(f"{params['ticker_symbol']} - 1-Year Price vs DCF Valuation Range", fontsize=14)
            ax.set_xlabel("Date", fontsize=12)
            ax.set_ylabel("Price ($ per share)", fontsize=12)
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.6)
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"Could not generate price comparison chart: {str(e)}")

        # FCF Projection Chart
        st.subheader("💵 Free Cash Flow Projections")
        fig, ax = plt.subplots(figsize=(12, 6))
        years_display = [idx.year for idx in proj_df.index]
        ax.bar(years_display, proj_df['FCF ($M)'], color='steelblue', alpha=0.7)
        ax.set_xlabel('Year')
        ax.set_ylabel('FCF ($M)')
        ax.set_title('Projected Free Cash Flow')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

    else:
        st.info("👈 Enter projection assumptions in the sidebar and click 'Calculate DCF' to build the model.")

# ==================== MAIN APP ====================

def main():
    # Title and navigation
    st.sidebar.title("📊 DCF Valuation Suite")

    page = st.sidebar.radio(
        "Navigation",
        ["Home", "WACC Calculator", "Historical Analysis", "DCF Model"],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")

    # Render selected page
    if page == "Home":
        render_home()
    elif page == "WACC Calculator":
        render_wacc()
    elif page == "Historical Analysis":
        render_historical()
    elif page == "DCF Model":
        render_dcf()

if __name__ == "__main__":
    main()
