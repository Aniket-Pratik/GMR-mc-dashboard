# Airport Monte Carlo Simulation Dashboard

A production-quality Streamlit dashboard for running Monte Carlo simulations on airport commercial optimization projects. This dashboard implements a detailed financial model with configurable parameters, multiple sampling methods, and comprehensive result analysis.

## 🚀 Features

### **Core Simulation**
- **15-year financial horizon** with configurable parameters
- **50,000 Monte Carlo runs** (configurable)
- **Multiple sampling methods**: Monte Carlo (MC) and Latin Hypercube Sampling (LHS)
- **Deterministic random seeds** for reproducible results

### **Financial Model**
- **Capex**: Triangular distribution (asymmetric overrun risk)
- **Revenue**: IPP uplift per passenger + base non-IPP revenue
- **Opex**: Truncated normal distribution per passenger
- **Growth**: Truncated normal passenger growth rates
- **Shocks**: Annual currency devaluation events (black swan)
- **Taxes**: Corporate tax calculations
- **IRR & NPV**: Financial performance metrics

### **Dashboard Interface**
- **Four main tabs**: Assumptions, Results, Sensitivity & Stress, Methods & Audit
- **Real-time parameter editing** with live updates
- **Scenario management**: Save/load simulation configurations
- **Interactive charts**: Plotly-based visualizations
- **Export functionality**: CSV data and PNG charts

### **Advanced Analytics**
- **Sensitivity analysis**: Spearman rank correlation tornado charts
- **Statistical summaries**: P10/P50/P90 percentiles
- **Probability metrics**: IRR below hurdle, negative IRR probabilities
- **Performance tracking**: Runtime monitoring and excluded runs

## 🛠️ Installation

### **Prerequisites**
- Python 3.9+
- pip package manager

### **Setup**
```bash
# Clone the repository
git clone <your-github-repo-url>
cd mc-dashboard

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### **Dependencies**
- `streamlit>=1.32` - Web dashboard framework
- `numpy>=1.26` - Numerical computations
- `scipy>=1.11` - Statistical distributions and LHS sampling
- `pandas>=2.1` - Data manipulation
- `plotly>=5.20` - Interactive charts
- `numpy-financial>=1.0` - Financial calculations (IRR, NPV)
- `pydantic>=2.6` - Data validation
- `joblib>=1.3` - Caching and parallel processing

## 🚀 Usage

### **Start the Dashboard**
```bash
# Activate virtual environment
source .venv/bin/activate

# Run the dashboard
streamlit run app.py --server.port 8501
```

### **Access the Dashboard**
Open your browser and navigate to: `http://localhost:8501`

### **Running Simulations**
1. **Go to Assumptions tab**
2. **Adjust parameters** as needed
3. **Click "Run Simulation"**
4. **View results** in the Results tab
5. **Analyze sensitivity** in the Sensitivity & Stress tab

## 📊 Default Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Capex** | €514M - €756M | Triangular distribution |
| **Growth** | 3.6% ± 1.5% | Annual passenger growth |
| **IPP Uplift** | €15 - €22 | Revenue per passenger |
| **Opex per Pax** | €13.20 ± €0.66 | Operating cost per passenger |
| **Opening Pax** | 30 million | Initial passenger volume |
| **Hurdle IRR** | 12% | Minimum acceptable return |
| **Horizon** | 15 years | Project lifetime |
| **Runs** | 50,000 | Monte Carlo iterations |

## 🔧 Configuration

### **Parameter Ranges**
- **Capex**: Triangular distribution for asymmetric risk modeling
- **Growth**: Truncated normal (clipped at 0%) for realistic passenger growth
- **IPP**: Triangular distribution for commercial revenue upside
- **Opex**: Truncated normal (clipped at 0%) for cost control
- **Shocks**: Discrete probability events for currency devaluation

### **Sampling Methods**
- **Monte Carlo**: Standard random sampling
- **Latin Hypercube**: Stratified sampling for better coverage

## 📈 Output Metrics

### **Key Performance Indicators**
- **IRR Distribution**: P10, P50, P90 percentiles
- **NPV Analysis**: Present value of cash flows
- **Risk Metrics**: Probability of negative returns
- **Hurdle Analysis**: Probability below target IRR

### **Charts & Visualizations**
- **IRR Histogram**: Distribution with KDE overlay
- **IRR CDF**: Empirical cumulative distribution
- **NPV Histogram**: Net present value distribution
- **Tornado Chart**: Sensitivity analysis

## 🧪 Testing

Run the test suite to verify functionality:
```bash
# Install pytest
pip install pytest

# Run tests
pytest tests/
```

## 📁 Project Structure

```
mc-dashboard/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── .gitignore            # Git ignore rules
├── src/                  # Core modules
│   ├── __init__.py
│   ├── config.py         # Parameter models
│   ├── distributions.py  # Sampling functions
│   ├── financials.py     # IRR/NPV calculations
│   ├── simulation.py     # Monte Carlo engine
│   ├── sensitivity.py    # Correlation analysis
│   ├── plotting.py       # Chart generation
│   └── utils.py          # Helper functions
├── tests/                # Test suite
│   ├── test_distributions.py
│   ├── test_financials.py
│   └── test_simulation.py
└── scenarios/            # Saved configurations
```

## 🔍 Technical Details

### **Performance Optimizations**
- **Vectorized computations** using NumPy
- **Caching** with joblib for repeated simulations
- **Efficient sampling** with scipy.stats
- **Memory management** for large datasets

### **Statistical Methods**
- **Triangular distribution**: For asymmetric risk modeling
- **Truncated normal**: For bounded parameters
- **Latin Hypercube Sampling**: For improved coverage
- **Spearman correlation**: For sensitivity analysis

## 🚨 Troubleshooting

### **Common Issues**
1. **Port conflicts**: Use `--server.port <port>` to specify different port
2. **Memory issues**: Reduce number of runs for large simulations
3. **Import errors**: Ensure virtual environment is activated
4. **Chart display**: Check browser compatibility

### **Performance Tips**
- Use LHS sampling for better convergence
- Reduce runs for quick testing (1,000-10,000)
- Monitor memory usage for large simulations

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For issues and questions:
- Create a GitHub issue
- Check the troubleshooting section
- Review the test suite for examples

---

**Built with ❤️ using Streamlit, NumPy, and Plotly**
