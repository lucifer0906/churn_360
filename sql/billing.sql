with bills as (
  select *, ntile(4) over(order by MonthlyCharges, customerID) as bill_quartile
  from population
)
select bill_quartile, count(*) customers, min(MonthlyCharges) min_bill,
       max(MonthlyCharges) max_bill, avg(churned) churn_rate,
       sum(MonthlyCharges) total_bills, sum(MonthlyCharges*churned) churner_bills
from bills group by bill_quartile order by bill_quartile
