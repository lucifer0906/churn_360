with plan as (
  select Contract, count(*) customers, sum(churned) churners,
         avg(churned) churn_rate, avg(MonthlyCharges) average_bill
  from population group by Contract
)
select *, churners / sum(churners) over () as share_of_churn,
       churn_rate / (sum(churners) over () / sum(customers) over ()) as lift
from plan order by churners desc
