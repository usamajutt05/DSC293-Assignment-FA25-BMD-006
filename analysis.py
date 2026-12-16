
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import skew, norm, probplot
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
(OUT/"figures").mkdir(parents=True, exist_ok=True)
(OUT/"tables").mkdir(parents=True, exist_ok=True)

def save_table(df, name):
    df.to_csv(OUT/"tables"/name, index=True)

def describe_series(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    mode = s.mode()
    return {"count":len(s), "mean":s.mean(), "median":s.median(),
            "mode":mode.iloc[0] if len(mode) else np.nan, "min":s.min(),
            "max":s.max(), "range":s.max()-s.min(), "Q1":s.quantile(.25),
            "Q3":s.quantile(.75), "IQR":s.quantile(.75)-s.quantile(.25),
            "sample_variance":s.var(ddof=1), "sample_SD":s.std(ddof=1),
            "P90":s.quantile(.90), "skewness":s.skew(),
            "CV":s.std(ddof=1)/s.mean() if s.min()>=0 and abs(s.mean())>1e-9 else np.nan}

def common_clean(df, label):
    print(f"\\n{'='*72}\\n{label}\\n{'='*72}")
    print("A. DATA UNDERSTANDING & CLEANING")
    print("Dimensions:", df.shape)
    print("Types:\\n", df.dtypes)
    print("Missing values:\\n", df.isna().sum())
    print("Category labels:")
    for c in df.select_dtypes(include=["object", "category"]).columns:
        print(f"  {c}: {sorted(df[c].dropna().astype(str).unique().tolist())}")
    numeric = df.select_dtypes(include=[np.number])
    negative_counts = (numeric < 0).sum()
    print("Negative numeric values (review against domain rules):\\n", negative_counts[negative_counts > 0])
    before=len(df)
    df=df.drop_duplicates().copy()
    print("Before/after records:", before, "/", len(df))
    print("Cleaning note: exact duplicates removed; missing values are reported, not silently imputed.")
    return df

def stats_and_visuals(df, y, group, prefix, title):
    print("\\nC. DESCRIPTIVE STATISTICS")
    desc=pd.DataFrame([describe_series(df[y])], index=[y]).T
    print(desc)
    save_table(desc, f"{prefix}_descriptive_statistics.csv")
    print("\\nD. EXPLORATORY VISUALIZATION")
    # grouped frequency table
    freq=pd.cut(df[y].dropna(), bins=10).value_counts().sort_index()
    freq.to_csv(OUT/"tables"/f"{prefix}_frequency_table.csv")
    plt.figure(); df[y].hist(bins=15); plt.title(f"{title}: {y} distribution"); plt.xlabel(y); plt.ylabel("Frequency")
    plt.tight_layout(); plt.savefig(OUT/"figures"/f"{prefix}_histogram.png"); plt.close()
    plt.figure(); df.boxplot(column=y, by=group); plt.title(f"{title}: {y} by {group}"); plt.suptitle(""); plt.xlabel(group); plt.ylabel(y)
    plt.tight_layout(); plt.savefig(OUT/"figures"/f"{prefix}_boxplot.png"); plt.close()
    means=df.groupby(group, observed=False)[y].mean()
    means.plot(kind="bar", title=f"Mean {y} by {group}", ylabel=y, xlabel=group, rot=0)
    plt.tight_layout(); plt.savefig(OUT/"figures"/f"{prefix}_bar.png"); plt.close()
    return desc

def anomalies(df, y, prefix):
    print("\\nE. ANOMALIES & RANKING")
    s=df[y].dropna(); q1,q3=s.quantile([.25,.75]); iqr=q3-q1
    low,high=q1-1.5*iqr,q3+1.5*iqr
    z=(s-s.mean())/s.std(ddof=1)
    print("Five-number summary:", s.min(), q1, s.median(), q3, s.max())
    print("1.5*IQR fences:", low, high, "| outlier count:", ((s<low)|(s>high)).sum())
    print("Top 3:\\n",df.loc[s.nlargest(3).index])
    print("Bottom 3:\\n",df.loc[s.nsmallest(3).index])
    # Keep genuine observations; flag for review, do not delete automatically.
    pd.DataFrame({"value":s,"z_score":z,"is_outlier":(s<low)|(s>high)}).to_csv(OUT/"tables"/f"{prefix}_anomalies.csv",index=False)

def probability(df, y, event, prefix, threshold_label):
    print("\\nF. PROBABILITY & NORMALITY")
    s=df[y].dropna()
    empirical=event(s).mean()
    mu,sd=s.mean(),s.std(ddof=1)
    normal_prob=np.nan
    if threshold_label=="less_than_zero": normal_prob=norm.cdf(0,loc=mu,scale=sd)
    elif threshold_label=="less_than_minus_2": normal_prob=norm.cdf(-2,loc=mu,scale=sd)
    elif threshold_label=="greater_than_220": normal_prob=1-norm.cdf(220,loc=mu,scale=sd)
    print("Empirical event probability:",empirical)
    print("Fitted normal estimate:",normal_prob)
    print("Empirical P90:",s.quantile(.9)," | Normal-model P90:",norm.ppf(.9,loc=mu,scale=sd))
    print("Skewness:",s.skew(),"(interpret with histogram and Q-Q plot; normal model is an approximation).")
    plt.figure(); probplot(s,dist="norm",plot=plt); plt.title(f"{prefix}: Normal Q-Q plot")
    plt.tight_layout(); plt.savefig(OUT/"figures"/f"{prefix}_qq.png"); plt.close()

def regression(df, x, y, predict_x, prefix):
    print("\\nG. CORRELATION & REGRESSION")
    cols=[x,y]
    corr=df[cols].corr(method="pearson")
    print("Pearson correlation:\\n",corr)
    save_table(corr,f"{prefix}_regression_pair_correlation.csv")
    clean=df[cols].dropna()
    model=LinearRegression().fit(clean[[x]],clean[y])
    pred=model.predict(pd.DataFrame({x:[predict_x]}))[0]
    print(f"Model: {y} = {model.intercept_:.4f} + {model.coef_[0]:.4f}*{x}")
    print("R2:",model.score(clean[[x]],clean[y]),"| prediction at",predict_x,":",pred)
    plt.figure(); plt.scatter(clean[x],clean[y]); xx=np.linspace(clean[x].min(),clean[x].max(),100)
    plt.plot(xx,model.predict(pd.DataFrame({x:xx}))); plt.xlabel(x); plt.ylabel(y); plt.title(f"{prefix}: {y} vs {x}")
    plt.tight_layout(); plt.savefig(OUT/"figures"/f"{prefix}_scatter_regression.png"); plt.close()

def run_supermarket():
    d=common_clean(pd.read_csv(DATA/"01_supermarket.csv",parse_dates=["Date"]),"SCENARIO 1: SUPERMARKET")
    d["Net_Revenue"]=d.Gross_Sales-d.Discounts
    d["Total_Cost"]=d.Product_Cost+d.Operating_Expenses+d.Marketing_Expenses
    d["Profit"]=d.Net_Revenue-d.Total_Cost
    d["Margin_%"]=100*d.Profit/d.Net_Revenue.replace(0,np.nan)
    d["Spending_Per_Customer"]=d.Net_Revenue/d.Customers.replace(0,np.nan)
    d.to_csv(DATA/"01_supermarket_cleaned.csv",index=False)
    print("B. FINANCIAL MEASURES | Worked row 1:",d.iloc[0][["Net_Revenue","Total_Cost","Profit","Margin_%","Spending_Per_Customer"]].to_dict())
    corr_vars=["Customers","Units_Sold","Marketing_Expenses","Net_Revenue","Profit"]
    print("Required Pearson correlation matrix:\\n",d[corr_vars].corr()); save_table(d[corr_vars].corr(),"supermarket_correlation_matrix.csv")
    stats_and_visuals(d,"Profit","Promotion","supermarket","Supermarket")
    print("Mean profit by promotion:\\n",d.groupby("Promotion").Profit.mean())
    anomalies(d,"Profit","supermarket")
    probability(d,"Profit",lambda s:s<0,"supermarket","less_than_zero")
    regression(d,"Customers","Net_Revenue",160,"supermarket")
    print("\\nH. TIME SERIES: plot net revenue and trailing 7-day mean; latest mean is forecast.")
    d=d.sort_values("Date"); d["MA7"]=d.Net_Revenue.rolling(7).mean()
    plt.figure(); plt.plot(d.Date,d.Net_Revenue,label="Net revenue"); plt.plot(d.Date,d.MA7,label="7-day MA"); plt.legend(); plt.title("Supermarket net revenue trend"); plt.tight_layout(); plt.savefig(OUT/"figures/supermarket_trend.png"); plt.close()
    print("Next-day forecast:",d.MA7.iloc[-1])
    print("\\nI. WHAT-IF: Operating expenses +15%.")
    d["Profit_WhatIf"]=d.Net_Revenue-(d.Product_Cost+d.Operating_Expenses*1.15+d.Marketing_Expenses)
    print("Original total profit:",d.Profit.sum(),"What-if:",d.Profit_WhatIf.sum(),"Original aggregate margin:",100*d.Profit.sum()/d.Net_Revenue.sum(),"What-if margin:",100*d.Profit_WhatIf.sum()/d.Net_Revenue.sum(),"Loss days:",(d.Profit<0).sum(),"What-if loss days:",(d.Profit_WhatIf<0).sum())
    print("Recommendation: prioritize cost control while tracking promotion-level profit; customer growth matters only when incremental net revenue exceeds incremental costs.")

def run_cafeteria():
    d=common_clean(pd.read_csv(DATA/"02_cafeteria.csv",parse_dates=["Date"]),"SCENARIO 2: CAFETERIA")
    d["Customers"]=d.Student_Customers+d.Staff_Customers
    d["Revenue"]=d.Meals_Sold*d.Average_Meal_Price
    d["Cost"]=d.Ingredient_Cost+d.Staff_Cost+d.Utility_Cost
    d["Profit"]=d.Revenue-d.Cost
    d["Margin_%"]=100*d.Profit/d.Revenue.replace(0,np.nan)
    d["Waste_Rate_%"]=100*(d.Meals_Prepared-d.Meals_Sold)/d.Meals_Prepared.replace(0,np.nan)
    d.to_csv(DATA/"02_cafeteria_cleaned.csv",index=False)
    print("B. FINANCIAL MEASURES | Worked row 1:",d.iloc[0][["Customers","Revenue","Cost","Profit","Margin_%","Waste_Rate_%"]].to_dict())
    corr_vars=["Customers","Meals_Prepared","Meals_Sold","Waste_Rate_%","Profit"]
    print("Required Pearson correlation matrix:\\n",d[corr_vars].corr()); save_table(d[corr_vars].corr(),"cafeteria_correlation_matrix.csv")
    stats_and_visuals(d,"Meals_Sold","Academic_Activity","cafeteria","Cafeteria")
    print("Mean waste and profit by activity:\\n",d.groupby("Academic_Activity")[["Waste_Rate_%","Profit"]].mean())
    anomalies(d,"Meals_Sold","cafeteria")
    probability(d,"Meals_Sold",lambda s:s>220,"cafeteria","greater_than_220")
    regression(d,"Customers","Meals_Sold",220,"cafeteria")
    print("\\nH. TIME SERIES: 7-operating-day moving average (daily sample has no closed-day calendar).")
    d=d.sort_values("Date"); d["MA7"]=d.Meals_Sold.rolling(7).mean()
    plt.figure(); plt.plot(d.Date,d.Meals_Sold,label="Meals sold"); plt.plot(d.Date,d.MA7,label="7-day MA"); plt.legend(); plt.title("Cafeteria meal demand"); plt.tight_layout(); plt.savefig(OUT/"figures/cafeteria_trend.png"); plt.close()
    print("Next operating-day forecast:",d.MA7.iloc[-1])
    print("\\nI. WHAT-IF: prepare 10% fewer meals, rounded; never below sold.")
    d["Prepared_WhatIf"]=np.maximum(d.Meals_Sold,np.rint(d.Meals_Prepared*.9))
    d["Ingredient_WhatIf"]=d.Ingredient_Cost*(d.Prepared_WhatIf/d.Meals_Prepared)
    d["Profit_WhatIf"]=d.Revenue-(d.Ingredient_WhatIf+d.Staff_Cost+d.Utility_Cost)
    print("Original total profit:",d.Profit.sum(),"What-if:",d.Profit_WhatIf.sum(),"Original waste rate:",100*(d.Meals_Prepared.sum()-d.Meals_Sold.sum())/d.Meals_Prepared.sum(),"What-if waste rate:",100*(d.Prepared_WhatIf.sum()-d.Meals_Sold.sum())/d.Prepared_WhatIf.sum())
    print("Recommendation: forecast separately for regular, exam and event days; prepare closer to expected demand.")

def run_ecommerce():
    d=common_clean(pd.read_csv(DATA/"03_ecommerce.csv",parse_dates=["Date"]),"SCENARIO 3: E-COMMERCE")
    d["Retained_Orders"]=d.Orders_Received-d.Orders_Returned
    d["Net_Revenue"]=d.Retained_Orders*d.Average_Order_Value
    d["Cost"]=d.Advertising_Cost+d.Product_Cost+d.Delivery_Cost+d.Operating_Cost
    d["Profit"]=d.Net_Revenue-d.Cost
    d["Margin_%"]=100*d.Profit/d.Net_Revenue.replace(0,np.nan)
    d["Conversion_%"]=100*d.Orders_Received/d.Website_Visitors.replace(0,np.nan)
    d["Return_Rate_%"]=100*d.Orders_Returned/d.Orders_Received.replace(0,np.nan)
    d["Ad_Cost_Per_Retained"]=d.Advertising_Cost/d.Retained_Orders.replace(0,np.nan)
    d.to_csv(DATA/"03_ecommerce_cleaned.csv",index=False)
    print("B. FINANCIAL MEASURES | Worked row 1:",d.iloc[0][["Retained_Orders","Net_Revenue","Cost","Profit","Margin_%","Conversion_%","Return_Rate_%","Ad_Cost_Per_Retained"]].to_dict())
    corr_vars=["Advertising_Cost","Website_Visitors","Orders_Received","Net_Revenue","Profit"]
    print("Required Pearson correlation matrix:\\n",d[corr_vars].corr()); save_table(d[corr_vars].corr(),"ecommerce_correlation_matrix.csv")
    stats_and_visuals(d,"Profit","Marketing_Platform","ecommerce","E-commerce")
    print("Platform averages:\\n",d.groupby("Marketing_Platform")[["Profit","Ad_Cost_Per_Retained"]].mean())
    anomalies(d,"Profit","ecommerce")
    probability(d,"Profit",lambda s:s<0,"ecommerce","less_than_zero")
    regression(d,"Website_Visitors","Orders_Received",2500,"ecommerce")
    print("\\nH. TIME SERIES: retained-order revenue and trailing 7-day average.")
    d=d.sort_values("Date"); d["MA7"]=d.Net_Revenue.rolling(7).mean()
    plt.figure(); plt.plot(d.Date,d.Net_Revenue,label="Retained-order revenue"); plt.plot(d.Date,d.MA7,label="7-day MA"); plt.legend(); plt.title("E-commerce revenue trend"); plt.tight_layout(); plt.savefig(OUT/"figures/ecommerce_trend.png"); plt.close()
    print("Next-day forecast:",d.MA7.iloc[-1])
    print("\\nI. WHAT-IF: advertising cost +20%, all else unchanged.")
    d["Profit_WhatIf"]=d.Profit-.2*d.Advertising_Cost
    print("Original total profit:",d.Profit.sum(),"What-if:",d.Profit_WhatIf.sum(),"Original margin:",100*d.Profit.sum()/d.Net_Revenue.sum(),"What-if margin:",100*d.Profit_WhatIf.sum()/d.Net_Revenue.sum())
    print("This scenario is arithmetic sensitivity, not causal ad effectiveness; orders are held fixed.")
    print("Recommendation: compare retained-order profit and ad cost per retained order by platform before reallocating budget.")

def run_stocks():
    d=common_clean(pd.read_csv(DATA/"04_stocks.csv",parse_dates=["Date"]),"SCENARIO 4: STOCKS")
    d=d.sort_values("Date")
    for name in ["Bank","Tech","Energy","Market_Index"]:
        close="Market_Index" if name=="Market_Index" else f"{name}_Stock_Close"
        d[f"{name}_Return_%"]=100*d[close].pct_change()
    d.to_csv(DATA/"04_stocks_cleaned.csv",index=False)
    cols=["Bank_Return_%","Tech_Return_%","Energy_Return_%"]
    print("B. FINANCIAL MEASURES | Return = 100*(current close / previous close - 1). First return remains missing.")
    print("First worked return:",d[["Bank_Stock_Close","Bank_Return_%"]].iloc[:2].to_dict("records"))
    print("\\nC. DESCRIPTIVE STATISTICS")
    desc=pd.DataFrame({c:describe_series(d[c]) for c in cols}).T
    print(desc); save_table(desc,"stocks_return_statistics.csv")
    print("\\nD. DISTRIBUTION VISUALS")
    d[cols].hist(bins=15); plt.suptitle("Daily stock return distributions"); plt.tight_layout(); plt.savefig(OUT/"figures/stocks_histograms.png"); plt.close()
    plt.figure(); d[cols].plot(kind="box"); plt.title("Three-stock return box plots"); plt.ylabel("Daily return (%)"); plt.tight_layout(); plt.savefig(OUT/"figures/stocks_boxplot.png"); plt.close()
    d[cols].mean().plot(kind="bar",title="Mean daily returns",ylabel="Return (%)"); plt.tight_layout(); plt.savefig(OUT/"figures/stocks_mean_returns.png"); plt.close()
    print("\\nE. ANOMALIES & RANKING: Tech return")
    anomalies(d,"Tech_Return_%","stocks")
    probability(d,"Tech_Return_%",lambda s:s< -2,"stocks","less_than_minus_2")
    print("\\nG. CORRELATION & REGRESSION")
    retcols=cols+["Market_Index_Return_%"]; corr=d[retcols].corr(); print(corr); save_table(corr,"stocks_correlation.csv")
    clean=d[["Market_Index_Return_%","Tech_Return_%"]].dropna()
    model=LinearRegression().fit(clean[["Market_Index_Return_%"]],clean["Tech_Return_%"])
    print("Tech return on market: intercept",model.intercept_,"slope",model.coef_[0],"R2",model.score(clean[["Market_Index_Return_%"]],clean["Tech_Return_%"]),"prediction at +1%:",model.predict(pd.DataFrame({"Market_Index_Return_%":[1]}))[0])
    plt.figure(); plt.scatter(clean["Market_Index_Return_%"],clean["Tech_Return_%"]); xx=np.linspace(clean["Market_Index_Return_%"].min(),clean["Market_Index_Return_%"].max(),100); plt.plot(xx,model.predict(pd.DataFrame({"Market_Index_Return_%":xx}))); plt.xlabel("Market return (%)"); plt.ylabel("Tech return (%)"); plt.title("Tech vs market return"); plt.tight_layout(); plt.savefig(OUT/"figures/stocks_regression.png"); plt.close()
    print("\\nH. TIME SERIES: Tech close and trailing 7-trading-day average.")
    d["Tech_MA7"]=d.Tech_Stock_Close.rolling(7).mean()
    plt.figure(); plt.plot(d.Date,d.Tech_Stock_Close,label="Tech close"); plt.plot(d.Date,d.Tech_MA7,label="7-day MA"); plt.legend(); plt.title("Tech closing price"); plt.tight_layout(); plt.savefig(OUT/"figures/stocks_trend.png"); plt.close()
    print("Next-trading-day price forecast:",d.Tech_MA7.iloc[-1])
    print("\\nI. PORTFOLIO COMPARISON: daily rebalanced; initial PKR 500,000.")
    weights={"A":np.array([.6,.2,.2]),"B":np.array([1/3,1/3,1/3]),"C":np.array([.2,.6,.2])}
    r=d[cols].fillna(0).to_numpy()/100
    rows=[]
    for k,w in weights.items():
        pr=r@w; terminal=500000*np.prod(1+pr)
        rows.append({"Portfolio":k,"Mean_Return_%":np.mean(pr)*100,"SD_Return_%":np.std(pr,ddof=1)*100,"Terminal_Value_PKR":terminal})
    result=pd.DataFrame(rows); print(result); result.to_csv(OUT/"tables/stocks_portfolios.csv",index=False)
    print("This is fictional historical data, not a real investment recommendation.")

def run_households():
    d=common_clean(pd.read_csv(DATA/"05_households.csv"),"SCENARIO 5: HOUSEHOLDS")
    expense_cols=["Food_Expenses","Electricity_Bill","Gas_Bill","Housing_Cost","Education_Expenses","Transport_Expenses","Healthcare_Expenses","Other_Expenses"]
    d["Total_Expense"]=d[expense_cols].sum(axis=1)
    d["Savings"]=d.Monthly_Income-d.Total_Expense
    d["Savings_Rate_%"]=100*d.Savings/d.Monthly_Income.replace(0,np.nan)
    d["Per_Capita_Income"]=d.Monthly_Income/d.Family_Size.replace(0,np.nan)
    d.to_csv(DATA/"05_households_cleaned.csv",index=False)
    print("B. FINANCIAL MEASURES | Worked row 1:",d.iloc[0][["Total_Expense","Savings","Savings_Rate_%","Per_Capita_Income"]].to_dict())
    corr_vars=["Monthly_Income","Family_Size","Total_Expense","Savings"]
    print("Required Pearson correlation matrix:\\n",d[corr_vars].corr()); save_table(d[corr_vars].corr(),"households_correlation_matrix.csv")
    stats_and_visuals(d,"Savings","Income_Category","households","Households")
    print("Mean savings and deficit proportion by income category:\\n",d.groupby("Income_Category",observed=False).apply(lambda g:pd.Series({"Mean_Savings":g.Savings.mean(),"Deficit_Proportion":(g.Savings<0).mean()}),include_groups=False))
    anomalies(d,"Savings","households")
    probability(d,"Savings",lambda s:s<0,"households","less_than_zero")
    regression(d,"Monthly_Income","Total_Expense",100000,"households")
    print("\\nH. GROUP ANALYSIS: Urban vs Rural; time-series forecast not suitable because records are cross-sectional household observations.")
    print(d.groupby("Residential_Area").agg(Median_Savings=("Savings","median"),Mean_Savings_Rate=("Savings_Rate_%","mean")))
    print("\\nI. WHAT-IF: food +15%, electricity +20%.")
    d["Expense_WhatIf"]=d.Total_Expense+d.Food_Expenses*.15+d.Electricity_Bill*.20
    d["Savings_WhatIf"]=d.Monthly_Income-d.Expense_WhatIf
    d["Savings_Rate_WhatIf_%"]=100*d.Savings_WhatIf/d.Monthly_Income
    print("Total savings:",d.Savings.sum(),"What-if:",d.Savings_WhatIf.sum(),"Average savings rate:",d["Savings_Rate_%"].mean(),"What-if average:",d["Savings_Rate_WhatIf_%"].mean(),"Deficit households:",(d.Savings<0).sum(),"What-if:",(d.Savings_WhatIf<0).sum())
    print("Recommendation: prioritize expense support and budgeting guidance for categories with the highest deficit share; compare essential spending with income.")

def main():
    run_supermarket(); run_cafeteria(); run_ecommerce(); run_stocks(); run_households()
    print("\\nALL FIVE SCENARIOS COMPLETED. See results/figures and results/tables.")
if __name__=="__main__": main()
