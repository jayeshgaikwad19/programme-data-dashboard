-- Run with:  python run_queries.py
-- 1) Total cases per district
SELECT district, SUM(cases) AS total_cases
FROM weekly_cases GROUP BY district ORDER BY total_cases DESC;

-- 2) Average weekly cases per district per year
SELECT district, substr(week_start, 1, 4) AS year, ROUND(AVG(cases), 1) AS avg_weekly_cases
FROM weekly_cases GROUP BY district, year ORDER BY district, year;

-- 3) Weeks where a district had more than 30% above its own average
SELECT w.district, w.week_start, w.cases, ROUND(a.avg_cases, 1) AS district_avg
FROM weekly_cases w
JOIN (SELECT district, AVG(cases) AS avg_cases FROM weekly_cases GROUP BY district) a
  ON a.district = w.district
WHERE w.cases > 1.3 * a.avg_cases
ORDER BY w.cases DESC LIMIT 10;
