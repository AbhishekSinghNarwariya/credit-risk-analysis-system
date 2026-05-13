import sqlite3


# Create connection
conn = sqlite3.connect(
    "credit_risk.db",
    check_same_thread=False
)

cursor = conn.cursor()


# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS prediction_history (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    limit_balance INTEGER,

    age INTEGER,

    prediction TEXT,

    default_probability REAL
)
""")

conn.commit()


# Function to save prediction
def save_prediction(
    limit_balance,
    age,
    prediction,
    default_probability
):

    cursor.execute("""

    INSERT INTO prediction_history (

        limit_balance,
        age,
        prediction,
        default_probability

    )

    VALUES (?, ?, ?, ?)

    """, (

        limit_balance,
        age,
        prediction,
        default_probability

    ))

    conn.commit()


# Function to fetch history
def get_history():

    cursor.execute("""

    SELECT * FROM prediction_history
    ORDER BY id DESC

    """)

    rows = cursor.fetchall()

    return rows