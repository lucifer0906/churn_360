with plan as (
  select Contract, avg(churned) as baseline from population group by Contract
)
select Contract, PaymentMethod, count(*) as customers,
       avg(churned) as churn_rate, avg(churned) - max(plan.baseline) as gap_vs_contract
from population join plan using (Contract)
group by Contract, PaymentMethod order by Contract, customers desc
