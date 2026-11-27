
print("Welcome to Sales Forecasting System")
print("Time Series Analysis Project")
print("Let's Predict Future Sales!")
# Monthly Sales Data


months = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]


sales = [
    12000, 15000, 13000, 18000,
    20000, 25000, 22000, 27000,
    30000, 28000, 35000, 40000
]

print("Monthly Sales:")
print(months)
print(sales)

print("\nMONTHLY SALES REPORT")
print("----------------------------")

for i in range(len(months)):
    print(months[i], ":", sales[i])

# Calculate Total and Average Sales

total_sales = sum(sales)

average_sales = total_sales / len(sales)

print("\nSALES SUMMARY")
print("----------------------------")
print("Total Sales:", total_sales)
print("Average Sales:", average_sales)

import matplotlib.pyplot as ab

ab.plot(months, sales, marker='o')

ab.title("Monthly Sales Forecasting")
ab.xlabel("Months")
ab.ylabel("Sales Amount")

ab.grid(True)

ab.savefig("sales_graph.png")
print("Graph saved successfully!")


# Highest and Lowest Sales

highest_sales = max(sales)
lowest_sales = min(sales)

highest_month = months[sales.index(highest_sales)]
lowest_month = months[sales.index(lowest_sales)]

print("\nSALES PERFORMANCE")
print("----------------------------")
print("Highest Sales:", highest_month, highest_sales)
print("Lowest Sales:", lowest_month, lowest_sales)

# Machine Learning - Linear Regression

from sklearn.linear_model import LinearRegression

# Prepare training data
X = [[1], [2], [3], [4], [5], [6],
     [7], [8], [9], [10], [11], [12]]

y = sales

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)
accuracy = r2_score(y, model.predict(X))

print("\nMODEL ACCURACY")
print("R2 Score:", round(accuracy, 2))
print("Model Fit:", round(accuracy * 100, 2), "%")

print("Machine Learning Model Trained Successfully!")

# Predict Future Sales

future_months = [[13], [14], [15]]

predictions = model.predict(future_months)

print("\nFUTURE SALES PREDICTION")
print("----------------------------")

future_names = ["January (Next Year)", "February (Next Year)", "March (Next Year)"]

for i in range(len(future_months)):
    print(future_names[i], ":", round(predictions[i], 2))

# PROFESSIONAL SALES DASHBOARD

fig, axes = ab.subplots(2, 2, figsize=(12, 8))

# 1. Monthly Sales Trend
axes[0, 0].plot(months, sales, marker='o')
axes[0, 0].set_title("Monthly Sales Trend")
axes[0, 0].tick_params(axis='x', rotation=45)

# 2. Future Sales Prediction
axes[0, 1].bar(future_names, predictions)
axes[0, 1].set_title("Future Sales Forecast")
axes[0, 1].tick_params(axis='x', rotation=20)

# 3. Sales Summary
axes[1, 0].axis("off")
axes[1, 0].text(
    0.1, 0.7,
    f"Total Sales: Rs. {total_sales}\n\n"
    f"Average Sales: Rs. {average_sales:.2f}",
    fontsize=14
)
axes[1, 0].set_title("Sales Summary")

# 4. Best and Lowest Sales
axes[1, 1].axis("off")
axes[1, 1].text(
    0.1, 0.7,
    f"Highest Sales: Rs. {max(sales)}\n\n"
    f"Lowest Sales: Rs. {min(sales)}",
    fontsize=14
)
axes[1, 1].set_title("Sales Performance")

ab.tight_layout()
ab.savefig("sales_dashboard.png")

print("Professional Dashboard Created Successfully!")

# ACTUAL VS PREDICTED SALES GRAPH

ab.figure(figsize=(10, 5))

ab.plot(months, sales, marker='o', label='Actual Sales')

ab.plot(
    months,
    model.predict(X),
    marker='o',
    linestyle='--',
    label='Predicted Sales'
)

ab.title("Actual vs Predicted Sales")
ab.xlabel("Months")
ab.ylabel("Sales Amount")

ab.legend()
ab.xticks(rotation=45)
ab.tight_layout()

ab.savefig("sales_comparison.png")

print("Sales Comparison Graph Created Successfully!")
