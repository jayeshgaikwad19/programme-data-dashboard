import sqlite3

import pandas as pd

con = sqlite3.connect("programme.db")
for q in open("queries.sql").read().split(";"):
    body = "\n".join(l for l in q.splitlines() if not l.strip().startswith("--")).strip()
    if body:
        print(q.strip().splitlines()[0])
        print(pd.read_sql_query(body, con).to_string(index=False), "\n")
