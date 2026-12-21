
import pandas as pd
import numpy as np
from faker import Faker
import os
import json
import argparse

# -----------------------------
# 1. SETUP
# -----------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--lines", type=int, default=1000000)
parser.add_argument("--out", default="data/source/")
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
fake = Faker()
Faker.seed(args.seed)

os.makedirs(args.out, exist_ok=True)

print("Starting data generation...")

# -----------------------------
# 2. CUSTOMERS
# -----------------------------

n_customers = 50000

customers = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(1, n_customers + 1)],
    "first_name": [fake.first_name() for _ in range(n_customers)],
    "last_name": [fake.last_name() for _ in range(n_customers)],
    "email": [fake.email() for _ in range(n_customers)],
    "phone": [fake.phone_number() for _ in range(n_customers)],
    "city": rng.choice(["Kochi", "Trivandrum", "Kozhikode", "Thrissur"], n_customers),
    "region": rng.choice(["North", "Central", "South"], n_customers),
    "segment": rng.choice(["Regular", "Premium", "VIP"], n_customers),
    "registration_date": pd.to_datetime(
        "2022-01-01"
    ) + pd.to_timedelta(rng.integers(0, 730, n_customers), unit="D")
})

# Duplicate customer records: 1%
customers = pd.concat([
    customers,
    customers.sample(frac=0.01, random_state=args.seed)
], ignore_index=True)

# Messy city values: 2%
messy_indices = rng.choice(
    customers.index, size=int(len(customers) * 0.02), replace=False
)
customers.loc[messy_indices, "city"] = (
    customers.loc[messy_indices, "city"].str.upper() + " "
)

# -----------------------------
# 3. PRODUCTS
# -----------------------------

n_products = 1000

products = pd.DataFrame({
    "product_id": [f"P{i:04d}" for i in range(1, n_products + 1)],
    "product_name": [f"Product {i}" for i in range(1, n_products + 1)],
    "category": rng.choice(
        ["Electronics", "Clothing", "Home", "Food"], n_products
    ),
    "sub_category": rng.choice(
        ["General", "Premium", "Basic"], n_products
    ),
    "brand": rng.choice(["Brand A", "Brand B", "Brand C"], n_products),
    "unit_price": np.round(rng.uniform(100, 5000, n_products), 2),
    "unit_cost": np.round(rng.uniform(40, 3000, n_products), 2)
})

# Ensure costs are lower than prices
products["unit_cost"] = products["unit_price"] * rng.uniform(
    0.4, 0.85, n_products
)

# Inject product price issues: 0.5%
bad_products = rng.choice(
    products.index, size=5, replace=False
)
products.loc[bad_products[:2], "unit_price"] = np.nan
products.loc[bad_products[2:], "unit_price"] = (
    products.loc[bad_products[2:], "unit_cost"] - 10
)

# -----------------------------
# 4. STORES
# -----------------------------

n_stores = 25

stores = pd.DataFrame({
    "store_id": [f"S{i:02d}" for i in range(1, n_stores + 1)],
    "store_name": [f"Store {i}" for i in range(1, n_stores + 1)],
    "city": rng.choice(
        ["Kochi", "Trivandrum", "Kozhikode", "Thrissur"], n_stores
    ),
    "region": rng.choice(["North", "Central", "South"], n_stores),
    "store_type": rng.choice(["Flagship", "Express"], n_stores),
    "opened_date": pd.to_datetime("2018-01-01")
    + pd.to_timedelta(rng.integers(0, 2000, n_stores), unit="D")
})

# -----------------------------
# 5. ORDERS
# -----------------------------

n_orders = 400000

order_customers = rng.integers(0, n_customers, n_orders)
order_stores = rng.integers(0, n_stores, n_orders)

orders = pd.DataFrame({
    "order_id": [f"O{i:06d}" for i in range(1, n_orders + 1)],
    "customer_id": [f"C{i+1:05d}" for i in order_customers],
    "store_id": [f"S{i+1:02d}" for i in order_stores],
    "order_date": pd.to_datetime("2023-01-01")
    + pd.to_timedelta(
        rng.integers(0, 1096, n_orders), unit="D"
    ),
    "channel": rng.choice(["Online", "Offline"], n_orders),
    "payment_method": rng.choice(
        ["Cash", "Card", "UPI"], n_orders
    )
})

# Inject missing customer IDs: 0.5%
missing_count = int(n_orders * 0.005)
missing_idx = rng.choice(orders.index, missing_count, replace=False)
orders.loc[missing_idx, "customer_id"] = None

# Inject invalid store references: 0.3%
invalid_count = int(n_orders * 0.003)
invalid_idx = rng.choice(orders.index, invalid_count, replace=False)
orders.loc[invalid_idx, "store_id"] = "INVALID_STORE"

# Inject inconsistent dates: 0.3%
date_count = int(n_orders * 0.003)
date_idx = rng.choice(orders.index, date_count, replace=False)
orders["order_date"] = orders["order_date"].astype(str)
orders.loc[date_idx[:date_count // 2], "order_date"] = "31/02/2025"
orders.loc[date_idx[date_count // 2:], "order_date"] = "bad-date"

# -----------------------------
# 6. SALES DETAILS
# -----------------------------

n_lines = args.lines

# Give every order at least one line.
# Allocate remaining lines across orders, with a maximum of six.
extra_lines = n_lines - n_orders

if extra_lines < 0 or extra_lines > n_orders * 5:
    raise ValueError("Line count must allow 1 to 6 lines per order.")

slots = rng.choice(n_orders * 5, size=extra_lines, replace=False)
line_counts = 1 + np.bincount(slots // 5, minlength=n_orders)

line_order_indices = np.repeat(np.arange(n_orders), line_counts)

product_indices = rng.integers(0, n_products, n_lines)

sales_details = pd.DataFrame({
    "line_id": [f"L{i:07d}" for i in range(1, n_lines + 1)],
    "order_id": orders.iloc[line_order_indices]["order_id"].to_numpy(),
    "product_id": [f"P{i+1:04d}" for i in product_indices],
    "quantity": rng.integers(1, 6, n_lines),
    "unit_price": products.iloc[product_indices]["unit_price"].to_numpy(),
    "discount_pct": rng.choice(
        [0, 5, 10, 15, 20],
        size=n_lines,
        p=[0.70, 0.10, 0.08, 0.07, 0.05]
    )
})

# Inject invalid quantities: 0.2%
bad_qty_count = int(n_lines * 0.002)
bad_qty_idx = rng.choice(
    sales_details.index, bad_qty_count, replace=False
)
sales_details.loc[bad_qty_idx[:bad_qty_count // 2], "quantity"] = 0
sales_details.loc[bad_qty_idx[bad_qty_count // 2:], "quantity"] = -1

# Duplicate transactions: 0.5%
duplicate_lines = sales_details.sample(
    frac=0.005, random_state=args.seed
)
sales_details = pd.concat(
    [sales_details, duplicate_lines], ignore_index=True
)

# -----------------------------
# 7. SAVE CSV FILES
# -----------------------------

datasets = {
    "customers": customers,
    "products": products,
    "stores": stores,
    "orders": orders,
    "sales_details": sales_details
}

for name, df in datasets.items():
    path = os.path.join(args.out, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"{name}: {len(df):,} rows saved")

# -----------------------------
# 8. SAVE MANIFEST
# -----------------------------

manifest = {
    "seed": args.seed,
    "row_counts": {
        name: len(df) for name, df in datasets.items()
    },
    "injected_issues": {
        "duplicate_customers": int(n_customers * 0.01),
        "messy_city_values": len(messy_indices),
        "missing_customer_ids": missing_count,
        "invalid_store_references": invalid_count,
        "bad_dates": date_count,
        "invalid_quantities": bad_qty_count,
        "duplicate_transactions": len(duplicate_lines),
        "bad_product_prices": len(bad_products)
    }
}

manifest_path = os.path.join(args.out, "_manifest.json")

with open(manifest_path, "w") as file:
    json.dump(manifest, file, indent=4)

print("\nData generation completed!")
print("Manifest saved successfully.")

