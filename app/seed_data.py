"""Build the sample dataset the analyst agent works over.

A small e-commerce SQLite database: customers, products, orders, order_items.
The RNG is seeded, so every clone of this repo produces identical data and
demo questions have stable answers.

Usage:  python -m app.seed_data
"""

import random
import sqlite3
from datetime import date

from . import config

FIRST = ["Ava", "Ben", "Cara", "Dev", "Elle", "Finn", "Gia", "Hank", "Iris", "Jude",
         "Kai", "Lena", "Milo", "Nora", "Omar", "Pia", "Quinn", "Rhea", "Sam", "Tess"]
LAST = ["Adams", "Brooks", "Chen", "Diaz", "Evans", "Ford", "Gray", "Hale", "Ito",
        "Jones", "Khan", "Lee", "Moss", "Nash", "Ortiz", "Park", "Reed", "Shah",
        "Tran", "Vega"]
STATES = ["TX", "CA", "NY", "WA", "IL", "GA", "FL", "CO", "OH", "NC"]

CATALOG = {
    "Electronics": [("Wireless Earbuds", 79), ("Smart Speaker", 49), ("4K Webcam", 129),
                    ("Mechanical Keyboard", 99), ("USB-C Hub", 39), ("Fitness Tracker", 89)],
    "Home & Kitchen": [("French Press", 29), ("Chef Knife", 59), ("Air Fryer", 119),
                       ("Cast Iron Skillet", 45), ("Espresso Grinder", 149), ("Dutch Oven", 89)],
    "Outdoors": [("Trail Backpack", 109), ("Camp Stove", 69), ("Insulated Bottle", 34),
                 ("Headlamp", 24), ("Two-Person Tent", 159), ("Trekking Poles", 54)],
    "Books": [("Systems Design Primer", 42), ("Cookbook: Weeknights", 27),
              ("Sci-Fi Anthology", 19), ("Data Storytelling", 35), ("Trail Guides TX", 22)],
    "Toys & Games": [("Strategy Board Game", 44), ("Building Blocks Set", 59),
                     ("Puzzle 1000pc", 18), ("RC Car", 74), ("Card Game Pack", 15)],
}

# Relative demand per month, January 2025 through June 2026. The holiday
# bump at the end of 2025 makes seasonal questions interesting.
MONTH_WEIGHTS = [0.8, 0.8, 0.9, 0.9, 1.0, 1.0, 0.9, 1.0, 1.1, 1.2, 1.6, 2.0,
                 0.9, 0.9, 1.0, 1.0, 1.1, 1.1]

N_CUSTOMERS = 400
N_ORDERS = 6000


def random_day(rng: random.Random) -> str:
    month = rng.choices(range(len(MONTH_WEIGHTS)), weights=MONTH_WEIGHTS)[0]
    return date(2025 + month // 12, month % 12 + 1, rng.randrange(1, 29)).isoformat()


def build(db_path=None) -> str:
    rng = random.Random(42)
    path = db_path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, state TEXT,
                                joined_date TEXT);
        CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT,
                               price REAL);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER,
                             order_date TEXT, status TEXT);
        CREATE TABLE order_items (order_id INTEGER, product_id INTEGER,
                                  quantity INTEGER, unit_price REAL);
    """)

    db.executemany("INSERT INTO customers VALUES (?,?,?,?)", [
        (i, f"{rng.choice(FIRST)} {rng.choice(LAST)}", rng.choice(STATES), random_day(rng))
        for i in range(1, N_CUSTOMERS + 1)
    ])

    products = [(i + 1, name, category, float(price))
                for i, (category, name, price) in enumerate(
                    (category, name, price)
                    for category, items in CATALOG.items()
                    for name, price in items)]
    db.executemany("INSERT INTO products VALUES (?,?,?,?)", products)

    # A third of customers are repeat buyers who order more often.
    repeat_buyers = sorted(rng.sample(range(1, N_CUSTOMERS + 1), N_CUSTOMERS // 3))
    orders, items = [], []
    for order_id in range(1, N_ORDERS + 1):
        customer = (rng.choice(repeat_buyers) if rng.random() < 0.55
                    else rng.randrange(1, N_CUSTOMERS + 1))
        status = rng.choices(["delivered", "returned", "cancelled"],
                             weights=[0.90, 0.06, 0.04])[0]
        orders.append((order_id, customer, random_day(rng), status))
        for product_id in rng.sample(range(1, len(products) + 1), rng.randrange(1, 4)):
            items.append((order_id, product_id, rng.randrange(1, 4),
                          products[product_id - 1][3]))
    db.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    db.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)

    db.commit()
    counts = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
              for table in ("customers", "products", "orders", "order_items")}
    db.close()
    return f"Built {path}: " + ", ".join(f"{v} {k}" for k, v in counts.items())


if __name__ == "__main__":
    print(build())
