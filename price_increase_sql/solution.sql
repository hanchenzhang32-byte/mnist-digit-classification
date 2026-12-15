-- Implement your solution here
SELECT product
FROM (
    SELECT product,
           price - LAG(price) OVER (PARTITION BY product ORDER BY date) AS diff
    FROM price_updates
) AS changes
GROUP BY product
HAVING COUNT(diff) >= 1 AND MIN(diff) > 0;
