with groups as (
  select Contract, tenure_band, count(*) as customers, sum(churned) as churners,
         avg(churned) as churn_rate, sum(MonthlyCharges * churned) as churner_bills
  from population group by Contract, tenure_band
)
select dense_rank() over(order by churners desc) as volume_rank, *,
       sum(churners) over (order by churners desc, Contract, tenure_band rows unbounded preceding)
       /sum(churners) over () as cumulative_share
from groups order by volume_rank, Contract, tenure_band
